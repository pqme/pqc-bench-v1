"""Unit tests for parsing JUnit/Surefire XML test reports."""

from pqcbench.docker.surefire import (
    count_tests_without_classname,
    parse_surefire_reports,
    parse_surefire_xml,
)

_XML = """<?xml version="1.0" encoding="UTF-8"?>
<testsuite>
  <testcase classname="org.example.FooTest" name="testBar" time="0.01"/>
  <testcase classname="org.example.FooTest" name="testBaz" time="0.02">
    <failure message="expected true">AssertionError</failure>
  </testcase>
  <testcase classname="org.example.FooTest" name="testSkipped" time="0">
    <skipped/>
  </testcase>
</testsuite>
"""


def test_parse_surefire_xml() -> None:
    result = parse_surefire_xml(_XML)
    assert result == {
        "org.example.FooTest#testBar": True,
        "org.example.FooTest#testBaz": False,
    }
    assert "org.example.FooTest#testSkipped" not in result


def test_parse_surefire_xml_error_counts_as_failure() -> None:
    xml = """<?xml version="1.0"?>
<testsuite>
  <testcase classname="a.B" name="c"><error message="boom"/></testcase>
</testsuite>
"""
    assert parse_surefire_xml(xml) == {"a.B#c": False}


def test_parse_surefire_reports_concatenated() -> None:
    concatenated = _XML + _XML.replace("FooTest", "BarTest")
    result = parse_surefire_reports(concatenated)
    assert result["org.example.FooTest#testBar"] is True
    assert result["org.example.BarTest#testBaz"] is False
    assert len(result) == 4


def test_parse_surefire_reports_concatenated_without_xml_declaration() -> None:
    # JunitXml.TestLogger (.NET) writes no <?xml ...?> declaration, so the only boundary
    # between two concatenated reports is the first one's closing </testsuites>.
    report = (
        "<testsuites>\n"
        '  <testsuite name="Unit.dll" tests="1">\n'
        '    <testcase classname="Ns.FooTest" name="Bar" time="0.01" />\n'
        "  </testsuite>\n"
        "</testsuites>"
    )
    concatenated = report + report.replace("FooTest", "BazTest")
    assert parse_surefire_reports(concatenated) == {"Ns.FooTest#Bar": True, "Ns.BazTest#Bar": True}
    # A run whose filter matched no tests writes a self-closing root.
    assert parse_surefire_reports("<testsuites />" + report) == {"Ns.FooTest#Bar": True}


def test_parse_surefire_reports_empty() -> None:
    assert parse_surefire_reports("") == {}
    assert parse_surefire_reports("   \n  ") == {}


_PYTEST_JUNIT_XML = """<?xml version="1.0" encoding="utf-8"?>
<testsuites>
  <testsuite name="pytest" errors="0" failures="1" skipped="1" tests="3">
    <testcase classname="tests.test_kex._TestSNTRUP761DH" name="test_sntrup761dh_errors" time="0.01"/>
    <testcase classname="tests.test_kex._TestSNTRUP761DH" name="test_sntrup761dh_bad_ciphertext" time="0.01">
      <failure message="AssertionError">boom</failure>
    </testcase>
    <testcase classname="tests.test_kex._TestSNTRUP761DH" name="test_sntrup761dh_unavailable" time="0.0">
      <skipped message="not available"/>
    </testcase>
  </testsuite>
</testsuites>
"""


def test_parse_surefire_xml_handles_pytest_nested_testsuites() -> None:
    result = parse_surefire_xml(_PYTEST_JUNIT_XML)
    assert result == {
        "tests.test_kex._TestSNTRUP761DH#test_sntrup761dh_errors": True,
        "tests.test_kex._TestSNTRUP761DH#test_sntrup761dh_bad_ciphertext": False,
    }
    assert "tests.test_kex._TestSNTRUP761DH#test_sntrup761dh_unavailable" not in result


_NODE_TEST_JUNIT_XML = """<?xml version="1.0" encoding="utf-8"?>
<testsuites>
\t<testsuite name="ML-DSA-44" time="0.01" tests="2" failures="0">
\t\t<testcase name="pubkey matches the ngcore vector" classname="test" time="0.001"/>
\t\t<testcase name="address matches the ngcore vector" classname="test" time="0.001">
\t\t\t<failure message="expected values to be strictly equal">AssertionError</failure>
\t\t</testcase>
\t</testsuite>
\t<testsuite name="SLH-DSA-128s" time="0.01" tests="1" failures="0">
\t\t<testcase name="pubkey matches the ngcore vector" classname="test" time="0.001"/>
\t</testsuite>
</testsuites>
"""


def test_parse_surefire_xml_substitutes_suite_name_for_nodes_generic_test_classname() -> None:
    result = parse_surefire_xml(_NODE_TEST_JUNIT_XML)
    assert result == {
        "ML-DSA-44#pubkey matches the ngcore vector": True,
        "ML-DSA-44#address matches the ngcore vector": False,
        "SLH-DSA-128s#pubkey matches the ngcore vector": True,
    }


def test_parse_surefire_xml_leaves_real_classname_test_alone_when_no_suite_name() -> None:
    xml = """<?xml version="1.0"?>
<testsuite>
  <testcase classname="test" name="c"/>
</testsuite>
"""
    assert parse_surefire_xml(xml) == {"test#c": True}


def test_parse_surefire_xml_finds_node_top_level_test_outside_any_testsuite() -> None:
    xml = """<?xml version="1.0"?>
<testsuites>
  <testsuite name="alpha">
    <testcase classname="test" name="check one"/>
  </testsuite>
  <testcase classname="test" name="top level test"/>
</testsuites>
"""
    assert parse_surefire_xml(xml) == {
        "alpha#check one": True,
        "test#top level test": True,
    }


_NO_CLASSNAME_XML = """<?xml version="1.0"?>
<testsuite>
  <testcase classname="kx" name="in_a_module"/>
  <testcase classname="" name="top_level_one"/>
  <testcase name="top_level_two"><failure message="x"/></testcase>
  <testcase classname="" name="top_level_skipped"><skipped/></testcase>
  <testcase classname="" name=""/>
</testsuite>
"""


def test_tests_without_a_classname_are_skipped_by_the_parser_and_counted() -> None:
    assert parse_surefire_xml(_NO_CLASSNAME_XML) == {"kx#in_a_module": True}
    # the skipped one is left out on purpose, and a nameless one is not a test
    assert count_tests_without_classname(_NO_CLASSNAME_XML) == 2


def test_count_tests_without_classname_adds_up_concatenated_reports() -> None:
    assert count_tests_without_classname(_NO_CLASSNAME_XML + _NO_CLASSNAME_XML) == 4
    assert count_tests_without_classname("") == 0
    assert count_tests_without_classname(_XML) == 0


_DUPLICATE_ID_XML = """<?xml version="1.0"?>
<testsuite>
  <testcase classname="a.MldsaKeyEncodingTest" name="[1] MLDSA44"/>
  <testcase classname="a.MldsaKeyEncodingTest" name="[1] MLDSA44"><failure/></testcase>
  <testcase classname="a.MldsaKeyEncodingTest" name="[2] MLDSA65"/>
</testsuite>
"""


def test_a_duplicated_id_passes_only_if_every_report_of_it_passed() -> None:
    """Gradle reports JUnit 5 parameterized tests by display name only, so two methods
    collide (cbssh); a failing one must not hide behind a passing one."""
    results = parse_surefire_xml(_DUPLICATE_ID_XML)
    assert results == {
        "a.MldsaKeyEncodingTest#[1] MLDSA44": False,
        "a.MldsaKeyEncodingTest#[2] MLDSA65": True,
    }


def test_a_duplicated_id_across_reports_passes_only_if_every_report_passed() -> None:
    passing = '<?xml version="1.0"?><testsuite><testcase classname="a.B" name="c"/></testsuite>'
    failing = (
        '<?xml version="1.0"?><testsuite><testcase classname="a.B" name="c"><error/></testcase>'
        "</testsuite>"
    )
    assert parse_surefire_reports(failing + "\n" + passing) == {"a.B#c": False}
    assert parse_surefire_reports(passing + "\n" + failing) == {"a.B#c": False}
