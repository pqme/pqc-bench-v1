"""Error text that contains square brackets (build output, MSBuild project properties) must
print as is, not be parsed as Rich markup: that crashed `discover-tests` with a MarkupError
instead of showing the failure it was reporting."""

from rich.console import Console
from rich.markup import escape


def test_bracketed_build_output_survives_the_error_line() -> None:
    message = "error CS0649 [/workspace/repo/src/X.csproj::TargetFramework=net9.0]"
    console = Console(record=True, width=200)
    console.print(f"[red]{escape(message)}[/red]")
    assert message in console.export_text()
