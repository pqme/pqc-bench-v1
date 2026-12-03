"""Unit tests for gold-patch size statistics."""

from __future__ import annotations

from pqcbench.authoring.patch_stats import patch_stats

_DIFF = """diff --git a/src/kex.go b/src/kex.go
index 1111111..2222222 100644
--- a/src/kex.go
+++ b/src/kex.go
@@ -1,3 +1,4 @@
 package kex
-var a = 1
+var a = 2
+var b = 3
@@ -10,2 +11,2 @@ func f() {
-	return 1
+	return 2
diff --git a/src/mlkem.go b/src/mlkem.go
new file mode 100644
index 0000000..3333333
--- /dev/null
+++ b/src/mlkem.go
@@ -0,0 +1,2 @@
+package kex
+// ---- separator that looks like a removal header
diff --git a/go.mod b/go.mod
index 4444444..5555555 100644
--- a/go.mod
+++ b/go.mod
@@ -1,1 +1,2 @@
 module x
+require y v1
diff --git a/testdata/blob.bin b/testdata/blob.bin
new file mode 100644
index 0000000..6666666
Binary files /dev/null and b/testdata/blob.bin differ
"""


def test_patch_stats_counts_source_changes_and_skips_dependency_files() -> None:
    stats = patch_stats(_DIFF)

    assert stats.files == 3  # kex.go, mlkem.go, blob.bin — go.mod excluded
    assert stats.new_files == 2
    assert stats.hunks == 3
    assert stats.lines_added == 5
    assert stats.lines_removed == 2


def test_patch_stats_honors_instance_dependency_paths() -> None:
    stats = patch_stats(_DIFF, dependency_paths=["src/mlkem.go"])

    assert stats.files == 2
    assert stats.new_files == 1
    assert stats.hunks == 2
    assert stats.lines_added == 3


def test_patch_stats_empty_diff() -> None:
    stats = patch_stats("")

    assert (stats.files, stats.hunks, stats.lines_added, stats.lines_removed) == (0, 0, 0, 0)
