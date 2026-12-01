"""Reusable assertions for adapter resource contracts."""

import pytest


def assert_resource_readonly(adapter, resource):
    """Check an adapter exposes its resource through a read-only property.

    Parameters
    ----------
    adapter : Instrument
        Adapter under inspection.
    resource : Resource
        Expected borrowed resource.
    """
    assert adapter.resource is resource
    with pytest.raises(AttributeError):
        adapter.resource = resource


def assert_borrowed_resource(adapter, resource):
    """Check the adapter retains the exact supplied shared resource.

    Parameters
    ----------
    adapter : Instrument
        Adapter under inspection.
    resource : Resource
        Expected borrowed resource.
    """
    assert adapter.resource is resource


def assert_disconnected_write_rejected(write, calls):
    """Check a disconnected setting write fails without native side effects.

    Parameters
    ----------
    write : callable
        Setting operation to invoke.
    calls : list
        Mutable native-call history that must remain unchanged.
    """
    before = list(calls)
    with pytest.raises(RuntimeError):
        write()
    assert calls == before


def assert_cleanup_idempotent(adapter, is_safe):
    """Check repeated cleanup succeeds and leaves the same safe state.

    Parameters
    ----------
    adapter : Instrument
        Adapter to clean up twice.
    is_safe : callable
        Returns whether the resulting state is safe.
    """
    adapter.cleanup()
    assert is_safe()
    adapter.cleanup()
    assert is_safe()
