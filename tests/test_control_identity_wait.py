"""Bounded command delivery must preserve identity and the absolute source expiry."""
import asyncio
import pytest
from bridge import server


def command(seq=1,session='test',connected=True):
    return server.ControlCommand(steering=.1,throttle=.2,brake=0.,trace_session=session,trace_seq=seq,
        feedback_deadline_enabled=True,feedback_deadline_physics_s=12.345,route_road_id='main' if connected else '')


@pytest.fixture(autouse=True)
def isolate(monkeypatch):
    monkeypatch.setattr(server,'latest_control_command',None)
    monkeypatch.setattr(server,'control_command_waiters',set())


def test_waiter_receives_new_identity_without_renewing_its_source_deadline():
    async def scenario():
        await server.set_control_command(command())
        task=asyncio.create_task(server.get_control_command(after_trace_session='test',after_trace_seq=1))
        await asyncio.sleep(0)
        assert not task.done() and len(server.control_command_waiters)==1
        await server.set_control_command(command())
        await asyncio.sleep(0)
        assert not task.done()
        await server.set_control_command(command(2))
        result=await asyncio.wait_for(task,2.)
        assert result['trace_seq']==2 and result['feedback_deadline_physics_s']==12.345
        assert not server.control_command_waiters
    asyncio.run(scenario())


def test_timeout_returns_held_identity_and_original_deadline():
    async def scenario():
        await server.set_control_command(command())
        result=await asyncio.wait_for(server.get_control_command(after_trace_session='test',after_trace_seq=1),2.)
        assert result['trace_seq']==1 and result['feedback_deadline_physics_s']==12.345
        assert not server.control_command_waiters
    asyncio.run(scenario())


def test_cancelled_request_does_not_leave_a_waiter_or_break_the_next_command():
    async def scenario():
        await server.set_control_command(command())
        task=asyncio.create_task(server.get_control_command(after_trace_session='test',after_trace_seq=1))
        await asyncio.sleep(0);task.cancel()
        with pytest.raises(asyncio.CancelledError):await task
        assert not server.control_command_waiters
        await server.set_control_command(command(2))
        assert (await server.get_control_command())['trace_seq']==2
    asyncio.run(scenario())


@pytest.mark.parametrize('connected,after_session,after_seq',[(False,'test',1),(True,'other',1),(True,'test',0)])
def test_legacy_or_already_new_commands_return_without_registering_a_wait(connected,after_session,after_seq):
    async def scenario():
        await server.set_control_command(command(connected=connected))
        task=asyncio.create_task(server.get_control_command(after_trace_session=after_session,after_trace_seq=after_seq))
        await asyncio.sleep(0)
        assert task.done() and not server.control_command_waiters
        assert (await task)['feedback_deadline_physics_s']==12.345
    asyncio.run(scenario())
