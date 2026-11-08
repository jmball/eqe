"""Reusable assertions for adapter resource contracts."""


def assert_resource_readonly(testcase, adapter, resource):
    """Check an adapter exposes its resource through a read-only property.

    Parameters
    ----------
    testcase : unittest.TestCase
        Assertion context.
    adapter : Instrument
        Adapter under inspection.
    resource : Resource
        Expected borrowed resource.
    """
    testcase.assertIs(adapter.resource, resource)
    with testcase.assertRaises(AttributeError):
        adapter.resource = resource


def assert_borrowed_resource(testcase, adapter, resource):
    """Check the adapter retains the exact supplied shared resource.

    Parameters
    ----------
    testcase : unittest.TestCase
        Assertion context.
    adapter : Instrument
        Adapter under inspection.
    resource : Resource
        Expected borrowed resource.
    """
    testcase.assertIs(adapter.resource, resource)


def assert_disconnected_write_rejected(testcase, write, calls):
    """Check a disconnected setting write fails without native side effects.

    Parameters
    ----------
    testcase : unittest.TestCase
        Assertion context.
    write : callable
        Setting operation to invoke.
    calls : list
        Mutable native-call history that must remain unchanged.
    """
    before = list(calls)
    with testcase.assertRaises(RuntimeError):
        write()
    testcase.assertEqual(calls, before)


def assert_cleanup_idempotent(testcase, adapter, verify):
    """Check repeated cleanup succeeds and leaves the same safe state.

    Parameters
    ----------
    testcase : unittest.TestCase
        Assertion context.
    adapter : Instrument
        Adapter to clean up twice.
    verify : callable
        Assertion callable for the resulting safe state.
    """
    adapter.cleanup()
    verify()
    adapter.cleanup()
    verify()
