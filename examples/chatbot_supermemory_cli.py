# A chatbot that remembers its user across sessions, with supermemory.
#
# Set LAZYLLM_SUPERMEMORY_API_KEY (keys come from https://console.supermemory.ai) and your chat model's key,
# such as LAZYLLM_QWEN_API_KEY, then run: python examples/chatbot_supermemory_cli.py
import lazyllm
from lazyllm import LOG
from lazyllm.tools.memory import Memory

chat = lazyllm.OnlineChatModule()
user_id = 'demo_user'
# Profile buckets sort what supermemory learns about the user into named sections
memory = Memory(source='supermemory', profile_buckets={
    'preferences': 'Tastes, habits and how the user likes answers',
    'projects': 'What the user is working on, and where it stands',
})
history = []

LOG.info('-' * 50)
LOG.info('Chatbot started. Special commands:')
LOG.info('  quit           : Exit the program')
LOG.info('  /profile       : Show what supermemory knows about you')
LOG.info('  /forget <what> : Find memories about something, and forget them')
LOG.info('-' * 50)

while True:
    query = input('\nquery: ').strip()

    if query == 'quit':
        break

    if query == '/profile':
        LOG.info(memory.get(user_id=user_id) or 'Nothing yet. New memories show up once supermemory has processed them.')
        continue

    if query.startswith('/forget '):
        try:
            # A dry run first: it shows what would be forgotten and changes nothing
            matches = memory.forget(query[len('/forget '):], user_id=user_id)
            if not matches:
                LOG.info('No memories match.')
                continue
            for match in matches:
                LOG.info(f'  - {match["memory"]}')
            if input('Forget these? [y/N] ').strip().lower() == 'y':
                forgotten = memory.forget_memories([match['id'] for match in matches], user_id=user_id)
                LOG.info(f'Forgot {len(forgotten)} memories.')
        except (ValueError, RuntimeError) as e:
            # Forgetting never fails quietly: a description that's too long, supermemory being down, or a memory
            # it couldn't forget shows here
            LOG.warning(f'Forgetting failed: {e}')
        continue

    # Recall the memories related to this message, then the user's profile
    remembered = memory.get(query, user_id=user_id)
    prompt = f'What you remember about the user:\n{remembered}\n\nUser: {query}' if remembered else query

    res = chat(prompt, llm_chat_history=history)
    LOG.info(f'AI  : {res}')

    # Save the exchange: supermemory turns it into memories and keeps the profile up to date
    memory.add(query, str(res), user_id=user_id)
    history.append([query, res])
