import functools
import hashlib
import json
import re
import threading
import time
from collections import OrderedDict
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, TypeVar, Union

from lazyllm import LOG, config
from lazyllm.components.formatter import decode_query_with_filepaths
from lazyllm.thirdparty import supermemory

from ..base import LazyLLMMemoryBase


config.add('supermemory_api_key', str, '', 'SUPERMEMORY_API_KEY', description='The API key for supermemory.')

# How many saved document ids a memory remembers, so history that's sent again costs no request.
_SAVED_IDS = 10000
# supermemory saves up to 600 documents in one request.
_MAX_BATCH = 600
# How many exchanges a memory keeps while supermemory is down or paused, to send with the next save. Apps that
# pass no history, such as memory_hook, would lose them otherwise.
_UNSENT = 1000
# How long a memory skips supermemory after an outage, so a chat doesn't wait on it every turn.
_PAUSE_SECONDS = 30.0
# How long a memory skips supermemory after it refuses the API key (401) or says the account is out of credits or
# quota (402). Only a person can fix either, so asking again every turn would only fill the log.
_REFUSED_PAUSE_SECONDS = 300.0
# The client a memory builds waits this long for an answer and doesn't retry: a retry can wait up to a minute on a
# rate limit, and a chat turn can't. A failure pauses supermemory instead.
_TIMEOUT_SECONDS = 10.0

# A user or agent id that goes into a namespace as it is. Namespaces allow letters, digits, '_', ':' and '-', up
# to 100 characters, and the readable form below uses two parts of at most 40 characters.
_PLAIN_ID = re.compile(r'[A-Za-z0-9_-]{1,40}')
_NAMESPACE = re.compile(r'[A-Za-z0-9_:-]{1,100}')
# Profile bucket limits from the supermemory API.
_BUCKET_NAME = re.compile(r'[a-z0-9][a-z0-9_-]{0,63}')
_MAX_BUCKETS = 50
_MAX_BUCKET_DESCRIPTION = 2000
_MAX_SUPPORTING_CONTEXT = 1500
# How many saves try to set a new namespace's buckets while it isn't ready or supermemory is down.
_BUCKET_TRIES = 3
# supermemory forgets up to 500 memories by id in one request, and takes up to 2000 characters to forget by
# meaning.
_MAX_FORGET = 500
_MAX_FORGET_QUERY = 2000
# How many of the ids supermemory couldn't forget an error names.
_SHOWN_FAILURES = 10
# Forgetting is never repeated on its own: a failure is reported instead.
_NO_RETRIES = {'max_retries': 0}
_NOTHING_FORGOTTEN = SimpleNamespace(matches=[], errors=[])

_T = TypeVar('_T')


class SupermemoryMemory():
    def __new__(cls, api_key: Union[str, Callable[[str], str], None] = None, topk: int = 10,
                **kwargs) -> LazyLLMMemoryBase:
        return OnlineSupermemoryMemory(api_key, topk=topk, **kwargs)


class OnlineSupermemoryMemory(LazyLLMMemoryBase):
    def __init__(self, api_key: Union[str, Callable[[str], str], None] = None, *, topk: int = 10, threshold: float = 0.3,
                 include_profile: bool = True, max_chars: int = 4000, profile_buckets: Optional[Dict[str, str]] = None,
                 supporting_context: Optional[str] = None, dreaming: Optional[str] = None,
                 namespace: Optional[Callable[[Optional[str], Optional[str]], str]] = None,
                 client: Optional[Any] = None, raise_on_failure: bool = False):
        if not 1 <= topk <= 100: raise ValueError(f'topk must be 1 to 100, got {topk}.')
        if not 0 <= threshold <= 1: raise ValueError(f'threshold must be 0 to 1, got {threshold}.')
        if max_chars < 1: raise ValueError(f'max_chars must be at least 1, got {max_chars}.')
        if len(supporting_context or '') > _MAX_SUPPORTING_CONTEXT:
            raise ValueError(f'supporting_context can be up to {_MAX_SUPPORTING_CONTEXT} characters.')
        if dreaming not in (None, 'dynamic', 'instant'):
            raise ValueError(f"dreaming must be 'dynamic' or 'instant', got {dreaming!r}.")
        _check_buckets(profile_buckets)
        if client is not None and isinstance(api_key, str):
            raise ValueError('Pass api_key or client, not both. A function api_key can go with a client.')
        super().__init__(topk=topk)
        self._threshold = threshold
        self._include_profile = include_profile
        self._max_chars = max_chars
        self._profile_buckets = dict(profile_buckets or {})
        self._supporting_context = supporting_context
        self._dreaming = dreaming
        self._namespace_of = namespace or _default_namespace
        # With a function api_key, every namespace gets a copy of the client with its own key. The copies share
        # one connection pool, and the first key builds the client when none is given.
        self._keys = api_key if callable(api_key) else None
        self._client = client
        if client is None and self._keys is None:
            self._client = _build_client(api_key or config['supermemory_api_key'] or None)
        self._raise_on_failure = raise_on_failure
        self._lock = threading.Lock()
        self._saved: 'OrderedDict[str, None]' = OrderedDict()
        self._unsent: 'OrderedDict[str, Tuple[str, Dict[str, Any]]]' = OrderedDict()
        self._namespaces_with_buckets = set()
        self._bucket_tries: Dict[str, int] = {}
        # When each pause ends, by namespace and action. None stands for every namespace, or every action.
        self._paused_until: Dict[Tuple[Optional[str], Optional[str]], float] = {}

    def _add(self, message: List[Dict[str, Any]], user_id: Optional[str] = None, agent_id: Optional[str] = None):
        namespace = self._namespace(user_id, agent_id)
        documents = [{'content': text, 'id': f'{namespace}.{hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]}',
                      'metadata': {'source': 'lazyllm'}} for text in _exchanges(message)]
        if self._supporting_context:
            for doc in documents: doc['supporting_context'] = self._supporting_context
        with self._lock:
            # Exchanges an earlier save couldn't send go first. The same exchange twice has one id, so it's sent once.
            waiting = [doc for doc_namespace, doc in self._unsent.values() if doc_namespace == namespace]
            documents = [doc for doc in {doc['id']: doc for doc in waiting + documents}.values()
                         if doc['id'] not in self._saved]
        if not documents: return
        results = self._save(namespace, documents)
        for item in results:
            if item.status == 'error':
                # Not marked saved, so it's sent again when the app passes it in history.
                LOG.warning(f'supermemory: could not save {item.id!r} in namespace {namespace!r}: {item.error}')
        with self._lock:
            for item in results:
                self._unsent.pop(item.id, None)
                if item.status != 'error': self._saved[item.id] = None
            while len(self._saved) > _SAVED_IDS: self._saved.popitem(last=False)
            set_buckets = (self._profile_buckets and namespace not in self._namespaces_with_buckets
                           and any(item.status != 'error' for item in results))
        # A namespace only takes buckets once it exists, so they're set after its first save.
        if set_buckets: self._add_buckets(namespace)

    def _add_buckets(self, namespace: str) -> None:
        if not self._raise_on_failure and self._paused(namespace, 'add profile buckets to'): return
        try:
            self._client_for(namespace).profiles.set_buckets(namespace, buckets=self._profile_buckets,
                                                             request_options=_NO_RETRIES)
        except Exception as e:
            if self._raise_on_failure: raise
            with self._lock:
                tries = self._bucket_tries[namespace] = self._bucket_tries.get(namespace, 0) + 1
            # A brand-new namespace can take a moment to exist, and an outage passes, so the buckets are tried again
            # after the next save, up to three times. A refused bucket is reported once.
            if tries < _BUCKET_TRIES and (_namespace_missing(e) or _is_outage(e)):
                if _is_outage(e): self._failed('add profile buckets to', namespace, e)
                return
            self._failed('add profile buckets to', namespace, e)
        with self._lock:
            self._namespaces_with_buckets.add(namespace)
            self._bucket_tries.pop(namespace, None)

    def _save(self, namespace: str, documents: List[Dict[str, Any]]) -> List[Any]:
        '''Save documents, up to 600 a request, and return supermemory's result for each one it answered for.'''
        results = []
        for start in range(0, len(documents), _MAX_BATCH):
            result = self._call('save to', namespace, functools.partial(
                self._save_batch, namespace, documents[start:start + _MAX_BATCH]))
            if result is None:
                # While supermemory is down, or paused for a refused key or an empty balance, the rest goes out with
                # the next save. A refused request isn't kept: sent again, it would be refused again and take every
                # later exchange down with it.
                if self._paused(namespace, 'save to'): self._keep_unsent(namespace, documents[start:])
                break
            results.extend(result.results)
        return results

    def _keep_unsent(self, namespace: str, documents: List[Dict[str, Any]]) -> None:
        with self._lock:
            for doc in documents:
                self._unsent[doc['id']] = (namespace, doc)
                self._unsent.move_to_end(doc['id'])
            dropped = max(0, len(self._unsent) - _UNSENT)
            for _ in range(dropped): self._unsent.popitem(last=False)
        if dropped:
            LOG.warning(f'supermemory: dropped {dropped} unsaved exchanges, the oldest, to keep the latest {_UNSENT}')

    def _save_batch(self, namespace: str, documents: List[Dict[str, Any]]) -> Any:
        options = {'dreaming': self._dreaming} if self._dreaming else {}
        return self._client_for(namespace).documents.batch_add(namespace, documents=documents, **options)

    def _get(self, query: Optional[str] = None, user_id: Optional[str] = None, agent_id: Optional[str] = None):
        namespace = self._namespace(user_id, agent_id)
        query = _text(query)
        found = None
        if query:
            found = self._call('search', namespace, lambda: self._client_for(namespace).search(
                namespace, query=query, search_mode='memories', limit=self._topk, threshold=self._threshold))
        profile = None
        if self._include_profile or not query:
            profile = self._call('read the profile of', namespace, lambda: self._read_profile(namespace))
        return _recall_text(found, profile, self._max_chars)

    def _read_profile(self, namespace: str) -> Optional[Any]:
        try:
            return self._client_for(namespace).profile(namespace)
        except supermemory.NotFoundError as e:
            # A user with nothing saved yet has no namespace, and so no profile.
            if _namespace_missing(e): return None
            raise

    def _client_for(self, namespace: str) -> Any:
        if self._keys is None: return self._client
        key = self._keys(namespace)
        if not key:
            # The SDK would send the request with another key, such as SUPERMEMORY_API_KEY.
            raise ValueError(f'The api_key function gave no supermemory key for namespace {namespace!r}.')
        with self._lock:
            if self._client is None: self._client = _build_client(key)
        return self._client.with_options(api_key=key)

    def _namespace(self, user_id: Optional[str], agent_id: Optional[str]) -> str:
        namespace = self._namespace_of(user_id, agent_id)
        if not (isinstance(namespace, str) and _NAMESPACE.fullmatch(namespace)):
            raise ValueError(f'Invalid supermemory namespace {namespace!r}: use up to 100 letters, digits, '
                             "'_', ':' or '-'.")
        return namespace

    def forget(self, query: str, user_id: Optional[str] = None, agent_id: Optional[str] = None, *,
               dry_run: bool = True) -> List[Dict[str, str]]:
        query = _text(query)
        if not 0 < len(query) <= _MAX_FORGET_QUERY:
            raise ValueError(f'forget needs a description of what to forget, up to {_MAX_FORGET_QUERY} characters.')
        namespace = self._namespace(user_id, agent_id)
        result = self._forget_call(namespace, lambda: self._client_for(namespace).memories.forget_matching(
            namespace, query=query, dry_run=dry_run, request_options=_NO_RETRIES))
        matches = [{'id': match.id, 'memory': match.memory} for match in result.matches]
        if not dry_run and result.errors:
            raise RuntimeError(_not_forgotten(namespace, result.errors, len(matches)))
        return matches

    def forget_memories(self, memory_ids: Union[str, Sequence[str]], user_id: Optional[str] = None,
                        agent_id: Optional[str] = None) -> List[Dict[str, str]]:
        namespace = self._namespace(user_id, agent_id)
        if isinstance(memory_ids, str): memory_ids = [memory_ids]
        ids = list(dict.fromkeys(memory_id for memory_id in memory_ids if memory_id))
        forgotten, failed = [], []
        for start in range(0, len(ids), _MAX_FORGET):
            try:
                result = self._forget_call(namespace, functools.partial(
                    self._forget_ids, namespace, ids[start:start + _MAX_FORGET]))
            except RuntimeError as e:
                if not forgotten: raise
                raise RuntimeError(f'{e} ({len(forgotten)} memories were already forgotten.)') from e
            forgotten.extend({'id': match.id, 'memory': match.memory} for match in result.matches)
            failed.extend(result.errors or [])
        # The ids supermemory couldn't forget, such as a missing one, raise once the others are forgotten.
        if failed: raise RuntimeError(_not_forgotten(namespace, failed, len(forgotten)))
        return forgotten

    def _forget_ids(self, namespace: str, memory_ids: List[str]) -> Any:
        return self._client_for(namespace).memories.forget(namespace, ids=memory_ids, request_options=_NO_RETRIES)

    def _forget_call(self, namespace: str, request: Callable[[], Any]) -> Any:
        '''Run a forget request. A forget that silently didn't happen is a privacy bug, so failures raise.'''
        try:
            return request()
        except Exception as e:
            # A user with nothing saved yet has no namespace, so there's nothing to forget.
            if _namespace_missing(e): return _NOTHING_FORGOTTEN
            raise RuntimeError(f'supermemory could not forget memories in namespace {namespace!r}: '
                               f'{_describe(e)}') from e

    def _call(self, action: str, namespace: str, request: Callable[[], _T]) -> Optional[_T]:
        '''Run a supermemory request that must not break or stall the app.'''
        if self._raise_on_failure: return request()
        if self._paused(namespace, action): return None
        try:
            return request()
        except Exception as e:
            self._failed(action, namespace, e)
            return None

    def _paused(self, namespace: str, action: str) -> bool:
        now, paused_until = time.monotonic(), self._paused_until
        return any(now < paused_until.get(key, 0.0)
                   for key in ((None, None), (None, action), (namespace, None), (namespace, action)))

    def _pause(self, namespace: Optional[str], action: Optional[str], seconds: float) -> None:
        now = time.monotonic()
        with self._lock:
            # Pauses that are over are dropped, so only the pauses in force are kept.
            paused_until = {key: until for key, until in self._paused_until.items() if until > now}
            paused_until[(namespace, action)] = max(paused_until.get((namespace, action), 0.0), now + seconds)
            self._paused_until = paused_until

    def _failed(self, action: str, namespace: str, error: Exception) -> None:
        status = getattr(error, 'status_code', None)
        if _is_outage(error):
            self._pause(None, None, _PAUSE_SECONDS)
            skipping = f', skipping supermemory for {_PAUSE_SECONDS:g} seconds'
        elif status in (401, 402):
            # A refused key stops every request made with it, and with an api_key function each namespace has its
            # own key. A 402 stops only the kind of request that got it, since search has a quota of its own.
            scope = namespace if self._keys is not None else None
            self._pause(scope, None if status == 401 else action, _REFUSED_PAUSE_SECONDS)
            if status == 402:
                skipping = ' (out of credits or quota), skipping that kind of request'
            else:
                skipping = f' (the API key was refused), skipping {"this namespace" if scope else "supermemory"}'
            skipping += f' for {_REFUSED_PAUSE_SECONDS:g} seconds'
        else:
            skipping = ''
        LOG.warning(f'supermemory: could not {action} namespace {namespace!r}{skipping}: {_describe(error)}')


def _exchanges(messages: List[Dict[str, Any]]) -> List[str]:
    '''Split messages into exchanges, a user message and the replies after it, as ``role: text`` lines.'''
    exchanges: List[List[str]] = []
    for message in messages:
        role = message.get('role')
        # System prompts, tool calls and tool output describe the app, not the user, so they aren't saved.
        if role not in ('user', 'assistant'): continue
        # Every user message starts an exchange, even one without text such as a photo, so the reply to it never
        # joins the exchange before it.
        if role == 'user' or not exchanges: exchanges.append([])
        text = _text(message.get('content'))
        if text: exchanges[-1].append(f'{role}: {text}')
    return ['\n\n'.join(lines) for lines in exchanges if lines]


def _text(content: Any) -> str:
    if isinstance(content, str):
        text = _query_text(content)
    elif isinstance(content, list):
        # Multimodal content: only its text parts are saved.
        text = '\n'.join(part['text'].strip() for part in content if isinstance(part, dict)
                         and part.get('type') == 'text' and isinstance(part.get('text'), str) and part['text'].strip())
    else:
        return ''
    # Half an emoji, or other text that isn't valid unicode, can't be sent, so it's replaced.
    return text.encode('utf-8', 'replace').decode('utf-8')


def _query_text(content: str) -> str:
    '''Return the text of a message. One with files, as LazyLLM's web module sends it, keeps its text only, so the
    paths of the files on the server are never saved or searched.'''
    try:
        query = decode_query_with_filepaths(content)
    except ValueError:
        return ''
    if isinstance(query, dict): query = query.get('query')
    return query.strip() if isinstance(query, str) else ''


def _build_client(api_key: Optional[str]) -> Any:
    # Without a key here, the SDK reads SUPERMEMORY_API_KEY.
    return supermemory.Supermemory(api_key=api_key, timeout=_TIMEOUT_SECONDS, max_retries=0)


def _check_buckets(buckets: Optional[Dict[str, str]]) -> None:
    if not buckets: return
    if len(buckets) > _MAX_BUCKETS: raise ValueError(f'profile_buckets can have up to {_MAX_BUCKETS} buckets.')
    for name, description in buckets.items():
        if not (isinstance(name, str) and _BUCKET_NAME.fullmatch(name)):
            raise ValueError(f'Invalid profile bucket name {name!r}: use up to 64 lowercase letters, digits, '
                             "'_' or '-', starting with a letter or digit.")
        if not (isinstance(description, str) and 0 < len(description) <= _MAX_BUCKET_DESCRIPTION):
            raise ValueError(f'The description of profile bucket {name!r} must be 1 to '
                             f'{_MAX_BUCKET_DESCRIPTION} characters.')


def _default_namespace(user_id: Optional[str], agent_id: Optional[str]) -> str:
    '''Return the namespace of one user and agent, ``lazyllm:<user>:<agent>`` when both ids allow it.

    Other ids are made readable and followed by a hash of the exact pair. Readable names have three parts and
    hashed ones four, so no chosen id can land in another user's namespace.
    '''
    user = 'default' if user_id is None else str(user_id)
    agent = 'default' if agent_id is None else str(agent_id)
    if _PLAIN_ID.fullmatch(user) and _PLAIN_ID.fullmatch(agent):
        return f'lazyllm:{user}:{agent}'
    digest = hashlib.sha256(json.dumps([user, agent]).encode('utf-8')).hexdigest()[:24]
    return f'lazyllm:{_readable(user)[:30]}:{_readable(agent)[:20]}:{digest}'


def _readable(value: str) -> str:
    return re.sub(r'[^A-Za-z0-9_-]', '_', value)


def _namespace_missing(error: Exception) -> bool:
    '''Tell supermemory's own "Namespace not found" from any other 404, such as one from a proxy.'''
    body = getattr(error, 'body', None)
    return (isinstance(error, supermemory.NotFoundError) and isinstance(body, dict)
            and 'namespace' in str(body.get('error', '')).lower())


def _is_outage(error: Exception) -> bool:
    '''Tell an outage, which passes, from a request supermemory refused.'''
    if isinstance(error, (supermemory.APIConnectionError, TimeoutError)): return True
    status = getattr(error, 'status_code', None)
    return isinstance(status, int) and (status in (408, 429) or status >= 500)


def _describe(error: Exception) -> str:
    return f'{type(error).__name__}: {error}'[:300]


def _not_forgotten(namespace: str, errors: List[Any], forgotten: int) -> str:
    shown = ', '.join(f'{error.id!r} ({error.error})' for error in errors[:_SHOWN_FAILURES])
    more = f' and {len(errors) - _SHOWN_FAILURES} more' if len(errors) > _SHOWN_FAILURES else ''
    return f'supermemory could not forget {shown}{more} in namespace {namespace!r}. Memories forgotten: {forgotten}.'


def _recall_text(found: Optional[Any], profile: Optional[Any], max_chars: int) -> str:
    '''Write the recalled memories as labelled sections, at most ``max_chars`` characters in all.

    Related memories come first, then the profile's buckets, then the rest of the profile. A memory that doesn't
    fit in what's left is left out whole, and one that's already shown isn't shown again, so a bucket keeps its
    memories even when the profile lists them too.
    '''
    seen = set()
    # The first section has no blank line before it, which the two extra characters make up for.
    left = max_chars + 2

    def take(title: str, items: Optional[List[Any]]) -> Tuple[str, List[str]]:
        nonlocal left
        texts = []
        for item in items or []:
            text = (getattr(item, 'memory', None) or '').strip()
            # A memory costs its text, '- ' and a line break. The first in a section also pays for the section's
            # title, ':', a line break and the blank line before it.
            cost = len(text) + 3 + (0 if texts else len(title) + 3)
            if text and text not in seen and cost <= left:
                seen.add(text)
                texts.append(text)
                left -= cost
        return title, texts

    sections = [take('Related memories', found.results if found else None)]
    if profile is not None:
        sections += [take(name.replace('_', ' ').replace('-', ' ').capitalize(), items)
                     for name, items in (profile.profile.buckets or {}).items()]
        sections += [take('About the user', profile.profile.static), take('Recent context', profile.profile.dynamic)]
    return '\n\n'.join(f'{title}:\n' + '\n'.join(f'- {text}' for text in texts) for title, texts in sections if texts)
