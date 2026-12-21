import json
import re
from types import SimpleNamespace

import httpx
import pytest
import supermemory

import lazyllm
from lazyllm import LOG
from lazyllm.tools.memory import Memory, memory_hook
from lazyllm.tools.memory import memory as memory_module


class FakeSupermemory(object):
    '''Answers like the supermemory API and records every request it gets.'''

    def __init__(self):
        self.requests = []
        self._queued = {}

    def queue(self, method, route, *responses):
        '''Answer the next requests to ``route`` with ``responses``, in order.'''
        self._queued.setdefault((method, route), []).extend(responses)

    def handler(self, request):
        body = json.loads(request.content) if request.content else None
        self.requests.append((request.method, request.url.path, body, request.headers.get('authorization')))
        route = request.url.path.split('/', 3)[3]
        queued = self._queued.get((request.method, route))
        if queued:
            response = queued.pop(0)
            if isinstance(response, Exception): raise response
            return response(body['documents']) if callable(response) else response
        if route == 'document/batch':
            results = [{'id': doc['id'], 'status': 'queued'} for doc in body['documents']]
            return httpx.Response(200, json={'results': results, 'count': len(results), 'failed': 0})
        if route == 'search': return httpx.Response(200, json={'results': [], 'searchTime': 1})
        if route == 'profile': return httpx.Response(200, json={'profile': {'static': [], 'dynamic': [], 'buckets': {}}})
        if route == 'profile/buckets': return httpx.Response(200, json={'buckets': body['buckets']})
        if route in ('memories', 'memories/semantic'):
            return httpx.Response(200, json={'count': 0, 'matches': [], 'errors': []})
        return httpx.Response(404, json={'error': 'Not found'})

    def client(self, api_key='sm_test', max_retries=0):
        return supermemory.Supermemory(api_key=api_key, max_retries=max_retries,
                                       http_client=httpx.Client(transport=httpx.MockTransport(self.handler)))

    def memory(self, **kwargs):
        kwargs.setdefault('client', self.client())
        return Memory(source='supermemory', **kwargs)

    def sent(self, method, route):
        return [(path, body) for m, path, body, _ in self.requests if m == method and path.endswith('/' + route)]


@pytest.fixture
def fake():
    return FakeSupermemory()


@pytest.fixture
def warnings(monkeypatch):
    messages = []
    monkeypatch.setattr(LOG, 'warning', lambda message, *args, **kwargs: messages.append(message))
    return messages


def test_saves_an_exchange_in_the_users_namespace(fake):
    memory = fake.memory()

    memory.add('I am vegetarian', 'Noted, no meat in your recipes.', user_id='alice')

    [(path, body)] = fake.sent('POST', 'document/batch')
    assert path == '/ns/lazyllm:alice:default/document/batch'
    [doc] = body['documents']
    assert doc['content'] == 'user: I am vegetarian\n\nassistant: Noted, no meat in your recipes.'
    assert doc['id'].startswith('lazyllm:alice:default.')
    assert doc['metadata'] == {'source': 'lazyllm'}


def test_history_that_was_already_saved_is_not_sent_again(fake):
    memory = fake.memory()

    memory.add('I am vegetarian', 'Noted.', user_id='alice')
    memory.add('Any dinner ideas?', 'Try a mushroom risotto.', user_id='alice', history=[['I am vegetarian', 'Noted.']])

    _, (_, second) = fake.sent('POST', 'document/batch')
    assert [doc['content'] for doc in second['documents']] == [
        'user: Any dinner ideas?\n\nassistant: Try a mushroom risotto.']


def test_after_a_restart_resent_history_keeps_its_id(fake):
    fake.memory().add('I am vegetarian', 'Noted.', user_id='alice')
    fake.memory().add('Any dinner ideas?', 'Try a risotto.', user_id='alice', history=[['I am vegetarian', 'Noted.']])

    (_, first), (_, second) = fake.sent('POST', 'document/batch')
    [saved] = first['documents']
    # Resending a document id with the same text leaves supermemory with one copy.
    assert saved in second['documents']


def test_an_exchange_that_failed_to_save_is_sent_again_next_time(fake):
    def reject_all(documents):
        results = [{'id': doc['id'], 'status': 'error', 'error': 'Processing failed'} for doc in documents]
        return httpx.Response(200, json={'results': results, 'count': 0, 'failed': len(results)})
    fake.queue('POST', 'document/batch', reject_all)
    memory = fake.memory()

    memory.add('I am vegetarian', 'Noted.', user_id='alice')
    memory.add('Any dinner ideas?', 'Try a risotto.', user_id='alice', history=[['I am vegetarian', 'Noted.']])

    _, (_, second) = fake.sent('POST', 'document/batch')
    assert [doc['content'] for doc in second['documents']] == [
        'user: I am vegetarian\n\nassistant: Noted.', 'user: Any dinner ideas?\n\nassistant: Try a risotto.']


def test_an_outage_never_breaks_the_app_and_pauses_supermemory(fake):
    fake.queue('POST', 'document/batch', httpx.Response(503, json={'error': 'Service unavailable'}))
    memory = fake.memory()

    memory.add('I am vegetarian', 'Noted.', user_id='alice')
    memory.add('Any dinner ideas?', 'Try a risotto.', user_id='alice')

    # After an outage supermemory is skipped for a while, so a chat doesn't wait on it every turn.
    assert len(fake.sent('POST', 'document/batch')) == 1


def test_a_refused_request_warns_without_pausing(fake):
    fake.queue('POST', 'document/batch', httpx.Response(403, json={'error': 'Namespace write access denied'}))
    memory = fake.memory()

    memory.add('I am vegetarian', 'Noted.', user_id='alice')
    memory.add('Any dinner ideas?', 'Try a risotto.', user_id='alice')

    assert len(fake.sent('POST', 'document/batch')) == 2


def test_a_refused_api_key_pauses_supermemory_for_5_minutes(fake, warnings, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr('lazyllm.tools.memory.supplier.supermemory.time', SimpleNamespace(monotonic=lambda: clock[0]))
    fake.queue('POST', 'document/batch', httpx.Response(401, json={'error': 'Invalid API key'}))
    memory = fake.memory()

    memory.add('I am vegetarian', 'Noted.', user_id='alice')
    clock[0] += 299
    memory.get('Any dinner ideas?', user_id='alice')
    memory.add('I live in Lisbon', 'Lovely.', user_id='alice')
    clock[0] += 2
    memory.add('Any dinner ideas?', 'Try a risotto.', user_id='alice')

    # Only a person can fix the key, so nothing goes out for 5 minutes, and what wasn't saved goes out after.
    assert [[doc['content'] for doc in body['documents']] for _, body in fake.sent('POST', 'document/batch')] == [
        ['user: I am vegetarian\n\nassistant: Noted.'],
        ['user: I am vegetarian\n\nassistant: Noted.', 'user: I live in Lisbon\n\nassistant: Lovely.',
         'user: Any dinner ideas?\n\nassistant: Try a risotto.']]
    assert len(fake.requests) == 2
    assert len(warnings) == 1 and 'API key was refused' in warnings[0]


def test_running_out_of_credits_pauses_only_the_kind_of_request_that_ran_out(fake):
    fake.queue('POST', 'search', httpx.Response(402, json={'error': 'Insufficient credits'}))
    memory = fake.memory()

    memory.get('Any dinner ideas?', user_id='alice')
    memory.add('I am vegetarian', 'Noted.', user_id='alice')
    memory.get('Any dinner ideas?', user_id='alice')

    # Search has a quota of its own, so saving and the profile carry on.
    assert len(fake.sent('POST', 'search')) == 1
    assert len(fake.sent('POST', 'document/batch')) == 1
    assert len(fake.sent('POST', 'profile')) == 2


def test_with_an_api_key_function_a_refused_key_pauses_only_its_namespace(fake):
    keys = {'lazyllm:alice:default': 'sm_revoked_key', 'lazyllm:bob:default': 'sm_bob_key'}
    fake.queue('POST', 'document/batch', httpx.Response(401, json={'error': 'Invalid API key'}))
    memory = fake.memory(api_key=keys.get)

    memory.add('I am vegetarian', 'Noted.', user_id='alice')
    memory.add('I live in Lisbon', 'Lovely.', user_id='bob')
    memory.add('Any dinner ideas?', 'Try a risotto.', user_id='alice')

    assert [path.split('/')[2] for path, _ in fake.sent('POST', 'document/batch')] == [
        'lazyllm:alice:default', 'lazyllm:bob:default']


def test_raise_on_failure_surfaces_every_error(fake):
    fake.queue('POST', 'document/batch', httpx.Response(401, json={'error': 'Invalid API key'}))

    with pytest.raises(supermemory.APIStatusError):
        fake.memory(raise_on_failure=True).add('I am vegetarian', 'Noted.', user_id='alice')


def test_recall_for_a_message_gives_related_memories_then_the_profile(fake):
    fake.queue('POST', 'search', httpx.Response(200, json={'searchTime': 3, 'results': [
        {'id': 'm1', 'memory': 'Alice is vegetarian', 'similarity': 0.9},
        {'id': 'm2', 'memory': 'Alice lives in Berlin', 'similarity': 0.5}]}))
    fake.queue('POST', 'profile', httpx.Response(200, json={'profile': {
        'static': [{'id': 'm2', 'memory': 'Alice lives in Berlin'}, {'id': 'm3', 'memory': 'Alice is a designer'}],
        'dynamic': [{'id': 'm4', 'memory': 'Alice is planning a dinner party'}],
        'buckets': {'food_notes': [{'id': 'm1', 'memory': 'Alice is vegetarian'},
                                   {'id': 'm5', 'memory': 'Alice is allergic to peanuts'}]}}}))
    memory = fake.memory(topk=5)

    recalled = memory.get('Any dinner ideas?', user_id='alice')

    [(path, body)] = fake.sent('POST', 'search')
    assert path == '/ns/lazyllm:alice:default/search'
    assert body == {'query': 'Any dinner ideas?', 'searchMode': 'memories', 'limit': 5, 'threshold': 0.3}
    assert [path for path, _ in fake.sent('POST', 'profile')] == ['/ns/lazyllm:alice:default/profile']
    # The app's own buckets come before the rest of the profile, and a memory that's already shown isn't repeated.
    assert recalled == ('Related memories:\n- Alice is vegetarian\n- Alice lives in Berlin\n\n'
                        'Food notes:\n- Alice is allergic to peanuts\n\n'
                        'About the user:\n- Alice is a designer\n\n'
                        'Recent context:\n- Alice is planning a dinner party')


def test_a_memory_in_a_bucket_and_the_profile_shows_under_the_bucket(fake):
    vegetarian = {'id': 'm1', 'memory': 'Alice is vegetarian'}
    fake.queue('POST', 'profile', httpx.Response(200, json={'profile': {
        'static': [vegetarian, {'id': 'm3', 'memory': 'Alice is a designer'}], 'dynamic': [],
        'buckets': {'diet': [vegetarian]}}}))

    assert fake.memory().get(user_id='alice') == 'Diet:\n- Alice is vegetarian\n\nAbout the user:\n- Alice is a designer'


def test_recall_without_a_message_is_the_profile(fake):
    fake.queue('POST', 'profile', httpx.Response(200, json={'profile': {
        'static': [{'id': 'm3', 'memory': 'Alice is a designer'}], 'dynamic': []}}))

    assert fake.memory().get(user_id='alice') == 'About the user:\n- Alice is a designer'
    assert fake.sent('POST', 'search') == []


def test_recall_can_leave_the_profile_out(fake):
    fake.queue('POST', 'search', httpx.Response(200, json={'searchTime': 3, 'results': [
        {'id': 'm1', 'memory': 'Alice is vegetarian', 'similarity': 0.9}]}))
    memory = fake.memory(include_profile=False)

    assert memory.get('Any dinner ideas?', user_id='alice') == 'Related memories:\n- Alice is vegetarian'
    assert fake.sent('POST', 'profile') == []


def test_a_user_with_nothing_saved_yet_recalls_nothing_quietly(fake, warnings):
    fake.queue('POST', 'profile', httpx.Response(404, json={'error': 'Namespace not found'}))

    assert fake.memory().get('Any dinner ideas?', user_id='alice') == ''
    assert warnings == []


@pytest.mark.parametrize('max_chars, recalled', [
    (57, 'Related memories:\n- Alice is vegetarian\n- Alice likes tea'),
    (56, 'Related memories:\n- Alice is vegetarian')])
def test_the_recalled_text_is_at_most_max_chars_long(fake, max_chars, recalled):
    fake.queue('POST', 'search', httpx.Response(200, json={'searchTime': 3, 'results': [
        {'id': 'm1', 'memory': 'Alice is vegetarian', 'similarity': 0.9},
        {'id': 'm2', 'memory': 'Alice once lived in a lighthouse on the coast of Maine', 'similarity': 0.8},
        {'id': 'm3', 'memory': 'Alice likes tea', 'similarity': 0.7}]}))
    memory = fake.memory(include_profile=False, max_chars=max_chars)

    # A memory that doesn't fit is left out whole, and a shorter one after it can still fit.
    assert memory.get('What should I drink?', user_id='alice') == recalled


@pytest.mark.parametrize('max_chars, recalled', [
    (78, 'Related memories:\n- Alice is vegetarian\n\nAbout the user:\n- Alice is a designer'),
    (77, 'Related memories:\n- Alice is vegetarian')])
def test_max_chars_counts_the_titles_and_lines_of_every_section(fake, max_chars, recalled):
    fake.queue('POST', 'search', httpx.Response(200, json={'searchTime': 3, 'results': [
        {'id': 'm1', 'memory': 'Alice is vegetarian', 'similarity': 0.9}]}))
    fake.queue('POST', 'profile', httpx.Response(200, json={'profile': {
        'static': [{'id': 's1', 'memory': 'Alice is a designer'}], 'dynamic': [], 'buckets': {}}}))

    assert fake.memory(max_chars=max_chars).get('What should I cook?', user_id='alice') == recalled


def test_every_user_and_agent_pair_gets_its_own_namespace(fake):
    memory = fake.memory()

    memory.add('I am vegetarian', user_id='alice')
    memory.add('I am vegetarian', user_id='alice', agent_id='chef')
    memory.add('I am vegetarian', user_id='bob')
    memory.add('I am vegetarian')

    assert [path for path, _ in fake.sent('POST', 'document/batch')] == [
        '/ns/lazyllm:alice:default/document/batch', '/ns/lazyllm:alice:chef/document/batch',
        '/ns/lazyllm:bob:default/document/batch', '/ns/lazyllm:default:default/document/batch']


def test_ids_with_other_characters_get_distinct_namespaces_that_fit_the_spec(fake):
    memory = fake.memory()
    pairs = [('alice@example.com', None), ('alice#example.com', None), ('alice_example_com', None),
             ('alice', 'chef'), ('alice:chef', None), ('张三', None), ('a' * 300, 'b' * 300)]

    for user_id, agent_id in pairs:
        memory.add('I am vegetarian', user_id=user_id, agent_id=agent_id)

    namespaces = [path.split('/')[2] for path, _ in fake.sent('POST', 'document/batch')]
    assert len(set(namespaces)) == len(pairs)
    assert all(re.fullmatch(r'[a-zA-Z0-9_:-]{1,100}', namespace) for namespace in namespaces)
    assert namespaces[0].startswith('lazyllm:alice_example_com:default:')
    assert namespaces[2] == 'lazyllm:alice_example_com:default'


def test_the_app_can_choose_the_namespace(fake):
    memory = fake.memory(namespace=lambda user_id, agent_id: f'user_{user_id}')

    memory.add('I am vegetarian', user_id='alice')

    [(path, body)] = fake.sent('POST', 'document/batch')
    assert path == '/ns/user_alice/document/batch'
    assert body['documents'][0]['id'].startswith('user_alice.')


def test_a_chosen_namespace_must_fit_the_spec(fake):
    memory = fake.memory(namespace=lambda user_id, agent_id: f'user {user_id}')

    with pytest.raises(ValueError, match='namespace'):
        memory.add('I am vegetarian', user_id='alice')
    assert fake.requests == []


def test_profile_buckets_are_set_once_per_namespace_after_its_first_save(fake):
    buckets = {'food_notes': 'Diets, allergies and favourite dishes'}
    memory = fake.memory(profile_buckets=buckets)

    memory.add('I am vegetarian', user_id='alice')
    memory.add('I love risotto', user_id='alice')
    memory.add('I am vegan', user_id='bob')

    # A namespace only takes buckets once it exists, so they follow its first save.
    assert [(method, path) for method, path, _, _ in fake.requests[:2]] == [
        ('POST', '/ns/lazyllm:alice:default/document/batch'), ('PUT', '/ns/lazyllm:alice:default/profile/buckets')]
    assert fake.sent('PUT', 'profile/buckets') == [
        ('/ns/lazyllm:alice:default/profile/buckets', {'buckets': buckets}),
        ('/ns/lazyllm:bob:default/profile/buckets', {'buckets': buckets})]


@pytest.mark.parametrize('buckets', [{'Food': 'Diets'}, {'food notes': 'Diets'}, {'f' * 65: 'Diets'},
                                     {'food': 'x' * 2001}, {f'topic{i}': 'Diets' for i in range(51)}])
def test_profile_buckets_must_fit_the_spec(fake, buckets):
    with pytest.raises(ValueError, match='bucket'):
        fake.memory(profile_buckets=buckets)


def test_saves_carry_the_supporting_context_and_dreaming_mode(fake):
    context = 'A cooking assistant. Remember diets, allergies and favourite cuisines.'
    memory = fake.memory(supporting_context=context, dreaming='instant')

    memory.add('I am vegetarian', user_id='alice')

    [(_, body)] = fake.sent('POST', 'document/batch')
    assert body['dreaming'] == 'instant'
    assert body['documents'][0]['supportingContext'] == context


@pytest.mark.parametrize('options', [{'supporting_context': 'x' * 1501}, {'dreaming': 'later'}, {'topk': 0},
                                     {'topk': 101}, {'threshold': 1.5}, {'max_chars': 0}])
def test_options_must_fit_the_spec(fake, options):
    with pytest.raises(ValueError):
        fake.memory(**options)


def test_each_namespace_can_use_its_own_scoped_key(fake):
    keys = {'lazyllm:alice:default': 'sm_alice_key', 'lazyllm:bob:default': 'sm_bob_key'}
    memory = fake.memory(api_key=keys.get)

    memory.add('I am vegetarian', user_id='alice')
    memory.get('Any dinner ideas?', user_id='bob')

    assert [(path.split('/')[2], key) for _, path, _, key in fake.requests] == [
        ('lazyllm:alice:default', 'Bearer sm_alice_key'), ('lazyllm:bob:default', 'Bearer sm_bob_key'),
        ('lazyllm:bob:default', 'Bearer sm_bob_key')]


def test_a_fixed_key_and_a_client_cannot_both_be_given(fake):
    with pytest.raises(ValueError, match='api_key'):
        fake.memory(api_key='sm_other_key')


def test_forget_shows_what_would_go_by_default(fake):
    fake.queue('DELETE', 'memories/semantic', httpx.Response(200, json={
        'count': 1, 'matches': [{'id': 'm9', 'memory': 'Alice lives at 1 Old Street'}], 'errors': []}))

    matches = fake.memory().forget('my old address', user_id='alice')

    assert matches == [{'id': 'm9', 'memory': 'Alice lives at 1 Old Street'}]
    assert fake.sent('DELETE', 'memories/semantic') == [
        ('/ns/lazyllm:alice:default/memories/semantic', {'query': 'my old address', 'dryRun': True})]


def test_forget_memories_forgets_exactly_the_given_ids_500_at_a_time(fake):
    fake.queue('DELETE', 'memories', httpx.Response(200, json={
        'count': 2, 'matches': [{'id': 'm0', 'memory': 'Alice lives at 1 Old Street'},
                                {'id': 'm1', 'memory': 'Alice works at Acme'}],
        'errors': []}))

    forgotten = fake.memory().forget_memories([f'm{i}' for i in range(501)], user_id='alice')

    assert [len(body['ids']) for _, body in fake.sent('DELETE', 'memories')] == [500, 1]
    assert forgotten == [{'id': 'm0', 'memory': 'Alice lives at 1 Old Street'},
                         {'id': 'm1', 'memory': 'Alice works at Acme'}]


def test_a_forget_that_fails_raises_and_is_not_retried(fake):
    fake.queue('DELETE', 'memories/semantic', httpx.Response(503, json={'error': 'Service unavailable'}))
    memory = fake.memory(client=fake.client(max_retries=2))

    with pytest.raises(RuntimeError, match='forget'):
        memory.forget('my old address', user_id='alice', dry_run=False)
    assert len(fake.requests) == 1


def test_forgetting_for_a_user_with_nothing_saved_finds_nothing(fake):
    fake.queue('DELETE', 'memories/semantic', httpx.Response(404, json={'error': 'Namespace not found'}))
    fake.queue('DELETE', 'memories', httpx.Response(404, json={'error': 'Namespace not found'}))
    memory = fake.memory()

    assert memory.forget('my old address', user_id='carol') == []
    assert memory.forget_memories(['m1'], user_id='carol') == []


def test_memory_without_a_source_picks_supermemory_when_only_its_key_is_set(fake):
    with lazyllm.config.temp('memu_api_key', ''), lazyllm.config.temp('mem0_api_key', ''), \
            lazyllm.config.temp('supermemory_api_key', 'sm_test'):
        memory = Memory(client=fake.client())

    memory.add('I am vegetarian', user_id='alice')

    assert [path for path, _ in fake.sent('POST', 'document/batch')] == ['/ns/lazyllm:alice:default/document/batch']


def test_memory_hook_saves_each_call_for_the_user_in_lazyllm_globals(fake, monkeypatch):
    built = []
    monkeypatch.setattr(memory_module, 'Memory', lambda: built.append(fake.memory()) or built[-1])
    monkeypatch.setattr(memory_module, '_hook_memory', None)
    chef = lazyllm.ActionModule(lambda query: 'Noted.')
    chef.register_hook(memory_hook)

    lazyllm.globals['user_id'] = 'alice'
    try:
        chef('I am vegetarian')
        chef('I live in Lisbon')
    finally:
        lazyllm.globals.pop('user_id', None)

    # One memory serves every call, so its client, what it saved and an outage pause carry over.
    assert len(built) == 1
    assert [(path, [doc['content'] for doc in body['documents']]) for path, body in fake.sent(
        'POST', 'document/batch')] == [
        ('/ns/lazyllm:alice:default/document/batch', ['user: I am vegetarian\n\nassistant: Noted.']),
        ('/ns/lazyllm:alice:default/document/batch', ['user: I live in Lisbon\n\nassistant: Noted.'])]


def test_only_the_text_of_user_and_assistant_messages_is_saved(fake):
    history = [{'role': 'system', 'content': 'You are a chef.'},
               {'role': 'user', 'content': [
                   {'type': 'text', 'text': 'Here is my fridge'},
                   {'type': 'image_url', 'image_url': {'url': 'https://example.com/fridge.png'}}]},
               {'role': 'assistant', 'content': None, 'tool_calls': [
                   {'id': 't1', 'type': 'function', 'function': {'name': 'look', 'arguments': '{}'}}]},
               {'role': 'tool', 'content': '{"items": ["eggs"]}', 'tool_call_id': 't1'},
               {'role': 'assistant', 'content': 'You have eggs.'}]

    fake.memory().add('Make me breakfast', 'Scrambled eggs it is.', user_id='alice', history=history)

    [(_, body)] = fake.sent('POST', 'document/batch')
    assert [doc['content'] for doc in body['documents']] == [
        'user: Here is my fridge\n\nassistant: You have eggs.',
        'user: Make me breakfast\n\nassistant: Scrambled eggs it is.']


def test_recall_during_an_outage_gives_nothing_and_skips_the_profile(fake):
    fake.queue('POST', 'search', httpx.ConnectError('Connection refused'))

    assert fake.memory().get('Any dinner ideas?', user_id='alice') == ''
    assert fake.sent('POST', 'profile') == []


def test_in_a_pipeline_the_memory_recalls_for_the_user_in_lazyllm_globals(fake):
    memory = fake.memory(include_profile=False)

    lazyllm.globals['user_id'] = 'alice'
    try:
        memory('Any dinner ideas?')
    finally:
        lazyllm.globals.pop('user_id', None)

    assert [path for path, _ in fake.sent('POST', 'search')] == ['/ns/lazyllm:alice:default/search']


def test_a_memory_without_any_key_fails_when_it_is_created(monkeypatch):
    monkeypatch.delenv('SUPERMEMORY_API_KEY', raising=False)

    with lazyllm.config.temp('supermemory_api_key', ''), pytest.raises(supermemory.SupermemoryError, match='api_key'):
        Memory(source='supermemory')


def test_the_same_exchange_twice_in_one_history_is_sent_once(fake):
    fake.memory().add('Hi again', 'Hello!', user_id='alice', history=[['Hi again', 'Hello!']])

    [(_, body)] = fake.sent('POST', 'document/batch')
    assert [doc['content'] for doc in body['documents']] == ['user: Hi again\n\nassistant: Hello!']


def test_a_blank_message_recalls_the_profile_without_searching(fake):
    fake.memory().get('   ', user_id='alice')

    assert fake.sent('POST', 'search') == []
    assert len(fake.sent('POST', 'profile')) == 1


@pytest.mark.parametrize('query', ['', '   ', 'x' * 2001])
def test_forget_needs_a_description_of_up_to_2000_characters(fake, query):
    with pytest.raises(ValueError, match='forget'):
        fake.memory().forget(query, user_id='alice')
    assert fake.requests == []


def test_the_memorys_own_client_never_waits_to_retry(fake, warnings, monkeypatch):
    # The SDK's retry waits as long as a rate limit asks, up to a minute, and a chat turn can't.
    real_client = supermemory.Supermemory
    monkeypatch.setattr(supermemory, 'Supermemory', lambda **kwargs: real_client(
        **kwargs, http_client=httpx.Client(transport=httpx.MockTransport(fake.handler))))
    fake.queue('POST', 'search', httpx.Response(429, headers={'Retry-After': '0'}, json={'error': 'Slow down'}))
    memory = Memory(source='supermemory', api_key='sm_test', include_profile=False)

    assert memory.get('What do I like?', user_id='alice') == ''
    assert len(fake.sent('POST', 'search')) == 1
    assert 'skipping supermemory' in warnings[0]


def test_a_long_history_is_saved_600_exchanges_per_request(fake):
    history = [[f'Fact number {i}', f'Noted {i}.'] for i in range(600)]

    fake.memory().add('One more fact', 'Noted.', user_id='alice', history=history)

    # supermemory takes up to 600 documents in one request.
    assert [len(body['documents']) for _, body in fake.sent('POST', 'document/batch')] == [600, 1]


def test_exchanges_that_could_not_be_saved_go_out_with_the_next_save(fake, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr('lazyllm.tools.memory.supplier.supermemory.time', SimpleNamespace(monotonic=lambda: clock[0]))
    fake.queue('POST', 'document/batch', httpx.Response(503, json={'error': 'Service unavailable'}))
    memory = fake.memory()

    memory.add('I am vegetarian', 'Noted.', user_id='alice')  # supermemory is down
    memory.add('I live in Lisbon', 'Lovely.', user_id='alice')  # skipped while supermemory is paused
    clock[0] += 31
    memory.add('Any dinner ideas?', 'Try a risotto.', user_id='alice')

    # The app passed no history, so without this the first two exchanges would be lost.
    assert [[doc['content'] for doc in body['documents']] for _, body in fake.sent('POST', 'document/batch')] == [
        ['user: I am vegetarian\n\nassistant: Noted.'],
        ['user: I am vegetarian\n\nassistant: Noted.', 'user: I live in Lisbon\n\nassistant: Lovely.',
         'user: Any dinner ideas?\n\nassistant: Try a risotto.']]


def test_a_memory_keeps_up_to_1000_exchanges_that_could_not_be_saved(fake, warnings, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr('lazyllm.tools.memory.supplier.supermemory.time', SimpleNamespace(monotonic=lambda: clock[0]))
    fake.queue('POST', 'document/batch', httpx.Response(503, json={'error': 'Service unavailable'}))
    memory = fake.memory()

    memory.add('Fact 1000', 'Noted.', user_id='alice', history=[[f'Fact {i}', 'Noted.'] for i in range(1000)])
    clock[0] += 31
    memory.add('One more fact', 'Noted.', user_id='alice')

    assert [len(body['documents']) for _, body in fake.sent('POST', 'document/batch')] == [600, 600, 401]
    assert any('dropped 1 unsaved' in message for message in warnings)


def test_a_save_supermemory_refuses_is_not_sent_again_with_the_next_save(fake, warnings):
    fake.queue('POST', 'document/batch', httpx.Response(400, json={'error': 'Invalid request'}))
    memory = fake.memory()

    memory.add('I am vegetarian', 'Noted.', user_id='alice')
    memory.add('I live in Lisbon', 'Lovely.', user_id='alice')

    # A refused exchange would be refused again, and would take every later exchange down with it.
    assert [[doc['content'] for doc in body['documents']] for _, body in fake.sent('POST', 'document/batch')] == [
        ['user: I am vegetarian\n\nassistant: Noted.'], ['user: I live in Lisbon\n\nassistant: Lovely.']]
    assert len(warnings) == 1


def test_the_reply_to_a_message_without_text_never_joins_the_exchange_before_it(fake):
    memory = fake.memory()
    memory.add('Hi', 'Hello!', user_id='alice')
    photo = {'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': 'https://example.com/cat.png'}}]}

    memory.add('Thanks!', 'Any time.', user_id='alice', history=[
        {'role': 'user', 'content': 'Hi'}, {'role': 'assistant', 'content': 'Hello!'},
        photo, {'role': 'assistant', 'content': "That's a cat."}])

    _, (_, second) = fake.sent('POST', 'document/batch')
    assert [doc['content'] for doc in second['documents']] == [
        "assistant: That's a cat.", 'user: Thanks!\n\nassistant: Any time.']


def test_a_message_with_files_is_saved_and_searched_without_the_file_paths(fake):
    from lazyllm.components.formatter import encode_query_with_filepaths
    query = encode_query_with_filepaths('What is in this photo?', ['/srv/uploads/alice/passport.jpg'])
    memory = fake.memory(include_profile=False)

    memory.add(query, 'A passport.', user_id='alice')
    memory.get(query, user_id='alice')

    [(_, saved)] = fake.sent('POST', 'document/batch')
    assert [doc['content'] for doc in saved['documents']] == ['user: What is in this photo?\n\nassistant: A passport.']
    assert [body['query'] for _, body in fake.sent('POST', 'search')] == ['What is in this photo?']


def test_text_that_is_not_valid_unicode_never_breaks_the_app(fake):
    fake.memory().add('I love \ud83d', 'Noted.', user_id='alice')  # half an emoji

    [(_, body)] = fake.sent('POST', 'document/batch')
    assert body['documents'][0]['content'] == 'user: I love ?\n\nassistant: Noted.'


@pytest.mark.parametrize('query', [['Any dinner ideas?'], {'query': 'Any dinner ideas?'}, 42])
def test_a_query_that_is_not_text_recalls_the_profile_without_breaking_the_app(fake, query):
    assert fake.memory().get(query, user_id='alice') == ''
    assert fake.sent('POST', 'search') == []
    assert len(fake.sent('POST', 'profile')) == 1


def test_a_namespace_whose_key_function_gives_no_key_is_skipped(fake, warnings, monkeypatch):
    # Without its own key, the request would go out with another one, here the org-wide key.
    monkeypatch.setenv('SUPERMEMORY_API_KEY', 'sm_org_wide')
    memory = fake.memory(api_key=lambda namespace: None)

    memory.add('I am vegetarian', 'Noted.', user_id='alice')

    assert fake.requests == []
    assert 'no supermemory key' in warnings[0]


def test_profile_buckets_are_tried_again_after_the_next_save_while_the_namespace_is_new(fake, warnings):
    fake.queue('PUT', 'profile/buckets', httpx.Response(404, json={'error': 'Namespace not found'}))
    memory = fake.memory(profile_buckets={'diet': 'Diets and allergies'})

    memory.add('I am vegetarian', 'Noted.', user_id='alice')
    memory.add('Any dinner ideas?', 'Try a risotto.', user_id='alice')
    memory.add('Thanks!', 'Enjoy.', user_id='alice')

    assert len(fake.sent('PUT', 'profile/buckets')) == 2
    assert warnings == []


def test_profile_buckets_are_tried_three_times_at_most(fake, warnings):
    fake.queue('PUT', 'profile/buckets', *[httpx.Response(404, json={'error': 'Namespace not found'}) for _ in range(3)])
    memory = fake.memory(profile_buckets={'diet': 'Diets and allergies'})

    for i in range(4): memory.add(f'Fact {i}', 'Noted.', user_id='alice')

    assert len(fake.sent('PUT', 'profile/buckets')) == 3
    assert len(warnings) == 1


def test_refused_profile_buckets_are_reported_once(fake, warnings):
    fake.queue('PUT', 'profile/buckets', httpx.Response(
        409, json={'error': 'An organization-level bucket cannot be changed'}))
    memory = fake.memory(profile_buckets={'diet': 'Diets and allergies'})

    memory.add('I am vegetarian', 'Noted.', user_id='alice')
    memory.add('Any dinner ideas?', 'Try a risotto.', user_id='alice')

    assert len(fake.sent('PUT', 'profile/buckets')) == 1
    assert len(warnings) == 1


def test_a_404_from_something_other_than_supermemory_is_never_read_as_nothing_to_forget(fake):
    # Say a proxy in front of supermemory answers 404 for every path: nothing was checked, let alone forgotten.
    fake.queue('DELETE', 'memories', httpx.Response(404, text='<html><body>Not Found</body></html>'))

    with pytest.raises(RuntimeError, match='forget'):
        fake.memory().forget_memories(['m1'], user_id='alice')


def test_a_profile_404_from_something_other_than_supermemory_is_reported(fake, warnings):
    fake.queue('POST', 'profile', httpx.Response(404, text='<html><body>Not Found</body></html>'))

    assert fake.memory().get(user_id='alice') == ''
    assert len(warnings) == 1


def test_forget_memories_takes_a_single_id_too(fake):
    fake.memory().forget_memories('m1', user_id='alice')

    assert [body['ids'] for _, body in fake.sent('DELETE', 'memories')] == [['m1']]


def test_a_forget_that_fails_partway_says_how_many_were_already_forgotten(fake):
    fake.queue('DELETE', 'memories', httpx.Response(200, json={
        'count': 500, 'matches': [{'id': f'm{i}', 'memory': f'Memory {i}'} for i in range(500)], 'errors': []}),
        httpx.Response(503, json={'error': 'Service unavailable'}))

    with pytest.raises(RuntimeError, match='500 memories were already forgotten'):
        fake.memory().forget_memories([f'm{i}' for i in range(501)], user_id='alice')


def test_ids_that_could_not_be_forgotten_raise_once_the_rest_are_forgotten(fake):
    fake.queue('DELETE', 'memories', httpx.Response(200, json={
        'count': 499, 'matches': [{'id': f'm{i}', 'memory': f'Memory {i}'} for i in range(1, 500)],
        'errors': [{'id': 'm0', 'error': 'Memory not found'}]}),
        httpx.Response(200, json={'count': 1, 'matches': [{'id': 'm500', 'memory': 'Memory 500'}], 'errors': []}))

    with pytest.raises(RuntimeError, match=r"could not forget 'm0' \(Memory not found\).*Memories forgotten: 500"):
        fake.memory().forget_memories([f'm{i}' for i in range(501)], user_id='alice')
    assert [len(body['ids']) for _, body in fake.sent('DELETE', 'memories')] == [500, 1]


def test_a_forget_by_meaning_that_could_not_forget_a_match_raises(fake):
    fake.queue('DELETE', 'memories/semantic', httpx.Response(200, json={
        'count': 1, 'matches': [{'id': 'm9', 'memory': 'Alice lives at 1 Old Street'}],
        'errors': [{'id': 'm8', 'error': 'Memory not found'}]}))

    with pytest.raises(RuntimeError, match=r"could not forget 'm8' \(Memory not found\).*Memories forgotten: 1"):
        fake.memory().forget('my old address', user_id='alice', dry_run=False)
