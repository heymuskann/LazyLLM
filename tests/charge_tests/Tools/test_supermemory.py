import os
import time
import uuid

import pytest


@pytest.mark.skipif(not os.getenv('LAZYLLM_SUPERMEMORY_API_KEY'), reason='LAZYLLM_SUPERMEMORY_API_KEY is not set')
class TestSupermemory(object):
    def test_supermemory(self):
        import supermemory
        from lazyllm.tools.memory import Memory

        user_id = f'charge_test_{uuid.uuid4().hex[:12]}'
        # Instant processing makes the new memory recallable sooner. Errors raise, so a failure shows its cause.
        # Recall leaves the profile out, so it passes only when search finds the memory.
        m = Memory(source='supermemory', dreaming='instant', include_profile=False, raise_on_failure=True)
        try:
            m.add('My order #5678 was for a "Super GPU", but it arrived damaged.',
                  'Sorry to hear that. I can help you return it.', user_id=user_id)

            recalled = ''
            deadline = time.monotonic() + 300
            while 'GPU' not in recalled and time.monotonic() < deadline:
                time.sleep(5)
                recalled = m.get('What arrived damaged?', user_id=user_id)
            assert 'GPU' in recalled

            matches = m.forget('the damaged GPU order', user_id=user_id)
            assert matches
            forgotten = m.forget_memories([match['id'] for match in matches], user_id=user_id)
            assert {memory['id'] for memory in forgotten} == {match['id'] for match in matches}
        finally:
            # The throwaway namespace can only be deleted with an org admin or owner key. With another key it stays.
            admin = supermemory.Supermemory(api_key=os.environ['LAZYLLM_SUPERMEMORY_API_KEY'])
            for _ in range(6):
                try:
                    admin.namespaces.delete(f'lazyllm:{user_id}:default')
                    break
                except supermemory.ConflictError:
                    time.sleep(10)  # still busy with the test's writes
                except supermemory.SupermemoryError:
                    break
