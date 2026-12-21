# flake8: noqa E501
import importlib
import functools
from .. import utils

_base_module = importlib.import_module('lazyllm.tools.memory.base')
_supermemory_module = importlib.import_module('lazyllm.tools.memory.supplier.supermemory')
add_base_chinese_doc = functools.partial(utils.add_chinese_doc, module=_base_module)
add_base_english_doc = functools.partial(utils.add_english_doc, module=_base_module)
add_chinese_doc = functools.partial(utils.add_chinese_doc, module=_supermemory_module)
add_english_doc = functools.partial(utils.add_english_doc, module=_supermemory_module)
add_example = functools.partial(utils.add_example, module=_supermemory_module)


add_base_chinese_doc('LazyLLMMemoryBase', '''\
长期记忆供应商的基类。供应商保存对话，并召回它对某个用户记住的内容，供应用放入提示词。

子类需要实现 ``_add(messages, user_id, agent_id)`` 和 ``_get(query, user_id, agent_id)``。以 query 调用实例时，会使用 ``lazyllm.globals`` 中的 ``user_id`` 和 ``agent_id`` 召回，因此记忆可以作为 pipeline 中的一步。

Args:
    topk (int): 针对一条消息召回的记忆条数，默认 10。
''')

add_base_english_doc('LazyLLMMemoryBase', '''\
Base class of the long-term memory suppliers. A supplier saves conversations and recalls what it remembers about a user, for the app to put in its prompt.

Subclasses implement ``_add(messages, user_id, agent_id)`` and ``_get(query, user_id, agent_id)``. Calling an instance with a query recalls for the ``user_id`` and ``agent_id`` in ``lazyllm.globals``, so a memory can be a step in a pipeline.

Args:
    topk (int): How many memories to recall for a message, default 10.
''')

add_base_chinese_doc('LazyLLMMemoryBase.add', '''\
保存一轮对话。

Args:
    query (str): 用户的消息。
    output (str or dict, optional): 回复，可以是文本或消息字典。
    history (list, optional): 此前的对话消息，格式与 ``ChatPrompter`` 接受的一致。
    user_id (str, optional): 记忆所属的用户。
    agent_id (str, optional): 对话所属的智能体。
''')

add_base_english_doc('LazyLLMMemoryBase.add', '''\
Save one turn of a conversation.

Args:
    query (str): The user's message.
    output (str or dict, optional): The reply, as text or as a message dict.
    history (list, optional): The earlier messages of the conversation, in any format ``ChatPrompter`` accepts.
    user_id (str, optional): Whose memory this is.
    agent_id (str, optional): Which agent the conversation is with.
''')

add_base_chinese_doc('LazyLLMMemoryBase.get', '''\
召回记忆中关于某个用户的内容，以文本形式返回，供提示词使用。

Args:
    query (str, optional): 要召回的消息。不传时，供应商返回该用户的概览。
    user_id (str, optional): 读取哪个用户的记忆。
    agent_id (str, optional): 读取哪个智能体的记忆。

Returns:
    str: 召回的记忆；没有记忆时返回空字符串。
''')

add_base_english_doc('LazyLLMMemoryBase.get', '''\
Recall what the memory holds about a user, as text for a prompt.

Args:
    query (str, optional): The message to recall for. Without it, the supplier returns an overview of the user.
    user_id (str, optional): Whose memory to read.
    agent_id (str, optional): Which agent's memory to read.

Returns:
    str: The recalled memories, or an empty string when there are none.
''')

add_chinese_doc('SupermemoryMemory', '''\
基于 supermemory（https://supermemory.ai）的长期记忆。通过 ``Memory(source='supermemory')`` 使用；如果只设置了 ``LAZYLLM_SUPERMEMORY_API_KEY`` 这一个记忆密钥，``Memory()`` 也会选择它。

- 每个用户和智能体的组合都有自己的 supermemory 命名空间：``lazyllm:<user_id>:<agent_id>``，缺少的 id 记为 ``default``。含有其他字符的 id 会转成可读形式，并附上这对 id 的哈希，因此两个用户永远不会共用一个命名空间。
- ``add`` 把每次交流（一条用户消息及其后的回复）按其文本生成的 id 只保存一次，所以再次传入的 history 不会被重复保存。系统提示词和工具消息不会被保存。带文件的消息只保存其文本，服务器上的文件路径不会被保存或检索。
- ``get(query)`` 先返回与消息相关的记忆，然后每个画像分组各一节，最后是画像的其余部分："About the user"（长期事实）和 "Recent context"（近期情况）。``get()`` 只返回画像。已显示过的记忆不会重复。
- 每个请求的超时为 10 秒，且不重试。连不上 supermemory 时，保存和召回只记录一条警告，应用照常运行：该记忆在 30 秒内跳过 supermemory，并保留最多 1000 次未能保存的交流，随下一次保存一起发送。supermemory 拒绝 API 密钥或账户额度用尽时，也会这样跳过 5 分钟：密钥被拒时，跳过用这个密钥发出的所有请求；额度用尽时，只跳过用尽额度的那类请求。

Args:
    api_key (str or Callable[[str], str], optional): supermemory 的 API 密钥。默认依次读取 ``LAZYLLM_SUPERMEMORY_API_KEY`` 和 ``SUPERMEMORY_API_KEY``。也可以传入一个函数，接收命名空间并返回密钥，从而让每个命名空间使用自己的密钥，例如每个用户一个限定范围的密钥。函数对某个命名空间不返回密钥时，会记录警告并跳过该命名空间，绝不会改用其他密钥。
    topk (int): 召回的相关记忆条数，1 到 100，默认 10。
    threshold (float): 相关记忆的最低相关度，0 到 1，默认 0.3。
    include_profile (bool): ``get(query)`` 是否同时返回画像，默认 True。
    max_chars (int): ``get`` 返回文本的最大字符数（含各节标题），默认 4000。放不下的记忆整条略去。
    profile_buckets (Dict[str, str], optional): 画像分组，名称到描述的映射，在每个命名空间第一次保存后设置；新命名空间尚未就绪时，会在之后的保存中再试，最多三次。最多 50 个，名称由小写字母、数字、``_`` 或 ``-`` 组成。
    supporting_context (str, optional): 不超过 1500 个字符的说明，告诉 supermemory 应该记住什么，每次保存时一并发送。
    dreaming (str, optional): 设为 ``'instant'`` 时每次保存都会立即处理，适合演示和测试，每个文档会多计一次操作。默认是 supermemory 的 ``'dynamic'``。
    namespace (Callable, optional): 一个 ``(user_id, agent_id) -> str`` 函数，改由它决定命名空间。
    client (supermemory.Supermemory, optional): 使用已配置好的客户端，例如经过代理或自托管的 base URL。此时使用它自己的超时设置；保存和召回使用它自己的重试设置，遗忘和设置画像分组从不重试。可以与密钥函数一起使用。
    raise_on_failure (bool): 出错时直接抛出异常，而不是记录警告，默认 False。
''')

add_english_doc('SupermemoryMemory', '''\
Long-term memory backed by supermemory (https://supermemory.ai). Use it through ``Memory(source='supermemory')``, or ``Memory()`` when ``LAZYLLM_SUPERMEMORY_API_KEY`` is the only memory key set.

- Each user and agent pair gets its own supermemory namespace: ``lazyllm:<user_id>:<agent_id>``, with ``default`` for a missing id. An id with other characters gets a readable form plus a hash of the exact pair, so two users never share a namespace.
- ``add`` saves each exchange (a user message and the replies after it) once, under an id made from its text, so history that's passed again isn't saved twice. System prompts and tool messages aren't saved. A message with files keeps its text only: the paths of the files on the server are never saved or searched.
- ``get(query)`` returns the memories related to the message, then one section per profile bucket, then the rest of the user's profile: "About the user" (lasting facts) and "Recent context". ``get()`` returns the profile only. A memory is never shown twice.
- Each request has a 10 second timeout and isn't retried. When supermemory can't be reached, saving and recall log a warning and the app carries on: that memory skips supermemory for 30 seconds, and keeps up to 1000 exchanges it couldn't save to send with the next save. When supermemory refuses the API key or the account runs out of credits, it's skipped the same way for 5 minutes: every request made with the refused key, or only the kind of request that ran out.

Args:
    api_key (str or Callable[[str], str], optional): A supermemory API key. Defaults to ``LAZYLLM_SUPERMEMORY_API_KEY``, then ``SUPERMEMORY_API_KEY``. A function that takes a namespace and returns a key gives each namespace its own key, such as a scoped key per user. When it returns no key for a namespace, that namespace is skipped with a warning, so another key is never used.
    topk (int): How many related memories to recall, 1 to 100, default 10.
    threshold (float): The lowest relevance, 0 to 1, a related memory needs, default 0.3.
    include_profile (bool): Whether ``get(query)`` also returns the profile, default True.
    max_chars (int): The longest the text ``get`` returns can be, in characters, section titles included, default 4000. A memory that doesn't fit is left out whole.
    profile_buckets (Dict[str, str], optional): Named profile sections, name to description, set on each namespace after its first save, and tried again after later saves, up to three times, while a new namespace isn't ready. Up to 50, named with lowercase letters, digits, ``_`` or ``-``.
    supporting_context (str, optional): Up to 1500 characters telling supermemory what to remember, sent with every save.
    dreaming (str, optional): ``'instant'`` processes each save right away, for demos and tests, and bills one extra operation per document. Defaults to supermemory's ``'dynamic'``.
    namespace (Callable, optional): A function ``(user_id, agent_id) -> str`` that picks the namespace instead.
    client (supermemory.Supermemory, optional): A configured client to use, such as one behind a proxy or with a self-hosted base URL. Its own timeout applies, and its own retries apply to saving and recall; forgetting and setting buckets are never retried. A key function can go with it.
    raise_on_failure (bool): Raise every error instead of logging a warning, default False.
''')

add_example('SupermemoryMemory', '''\
from lazyllm.tools.memory import Memory

memory = Memory(source='supermemory', profile_buckets={'food': 'Diets, allergies and favourite dishes'})
memory.add('I am vegetarian', 'Noted, no meat in your recipes.', user_id='alice')
print(memory.get('What should I cook tonight?', user_id='alice'))

matches = memory.forget('my diet', user_id='alice')  # a dry run: shows what would go
memory.forget_memories([m['id'] for m in matches], user_id='alice')
''')

add_chinese_doc('OnlineSupermemoryMemory', '''\
``SupermemoryMemory`` 和 ``Memory(source='supermemory')`` 返回的 supermemory 记忆。参数见 ``SupermemoryMemory``。
''')

add_english_doc('OnlineSupermemoryMemory', '''\
The supermemory memory that ``SupermemoryMemory`` and ``Memory(source='supermemory')`` return. See ``SupermemoryMemory`` for its arguments.
''')

add_chinese_doc('OnlineSupermemoryMemory.forget', '''\
按含义查找并遗忘某个用户的记忆。

默认只是预演：返回将被遗忘的记忆，不做任何改动。把返回的 id 传给 ``forget_memories``，即可准确遗忘这些记忆。被遗忘的记忆不再被召回，产生它们的对话仍会保留。

Args:
    query (str): 要遗忘的内容，不超过 2000 个字符，例如 "我以前的地址"。
    user_id (str, optional): 哪个用户的记忆。
    agent_id (str, optional): 哪个智能体的记忆。
    dry_run (bool): 只显示将被遗忘的记忆，默认 True。

Returns:
    List[Dict[str, str]]: 每条匹配记忆的 ``id`` 和 ``memory``。

Raises:
    RuntimeError: supermemory 未能完成操作，或有找到的记忆未能遗忘时抛出。
''')

add_english_doc('OnlineSupermemoryMemory.forget', '''\
Find a user's memories by meaning, and forget them.

By default it's a dry run: it returns what would be forgotten and changes nothing. Pass the ids it returns to ``forget_memories`` to forget exactly those. Forgotten memories leave recall, and the conversations they came from are kept.

Args:
    query (str): What to forget, up to 2000 characters, such as "my old address".
    user_id (str, optional): Whose memories.
    agent_id (str, optional): Which agent's memories.
    dry_run (bool): Only show what would be forgotten, default True.

Returns:
    List[Dict[str, str]]: The ``id`` and ``memory`` of each match.

Raises:
    RuntimeError: If supermemory could not do it, or could not forget some of the memories it found.
''')

add_chinese_doc('OnlineSupermemoryMemory.forget_memories', '''\
按 id 遗忘某个用户的记忆，例如 ``forget`` 预演返回的 id。

Args:
    memory_ids (str or Sequence[str]): 要遗忘的一个或多个记忆 id。
    user_id (str, optional): 哪个用户的记忆。
    agent_id (str, optional): 哪个智能体的记忆。

Returns:
    List[Dict[str, str]]: 每条已遗忘记忆的 ``id`` 和 ``memory``。

Raises:
    RuntimeError: supermemory 未能完成操作时抛出；中途失败时，错误信息会说明已遗忘了多少条记忆。部分 id 无法遗忘时（例如不存在的 id），会先遗忘其余的记忆，再在错误信息中列出这些 id。
''')

add_english_doc('OnlineSupermemoryMemory.forget_memories', '''\
Forget a user's memories by id, such as the ids a ``forget`` dry run returned.

Args:
    memory_ids (str or Sequence[str]): The id, or ids, of the memories to forget.
    user_id (str, optional): Whose memories.
    agent_id (str, optional): Which agent's memories.

Returns:
    List[Dict[str, str]]: The ``id`` and ``memory`` of each memory that was forgotten.

Raises:
    RuntimeError: If supermemory could not do it. When it fails partway, the message says how many memories were already forgotten. When it can't forget some of the ids, such as a missing one, it forgets the others first, and the message names those ids.
''')
