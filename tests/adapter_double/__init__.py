"""The seam's test double, its launch target and the conformance suite.

The double wraps no compiled executable (ASR-6, TO-3): its launch description starts the
session's Python on :mod:`tests.adapter_double.double_launch`, a script that writes four
depth values and a completion marker. It exists so the adapter seam is *exercised*, not
merely asserted, in a test tier that compiles nothing.
"""

#: The module that registers the double on import. A child process that reaches the double names it in
#: ``HHEMT_TEST_ADAPTER_MODULES``; a test in this process asks for the ``registered_double`` fixture.
REGISTERED_DOUBLE_MODULE = "tests.adapter_double.registered_double"
