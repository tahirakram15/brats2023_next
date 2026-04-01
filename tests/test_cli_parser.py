from src.cli import build_parser


def test_cli_parser_builds() -> None:
    p = build_parser()
    assert p is not None
