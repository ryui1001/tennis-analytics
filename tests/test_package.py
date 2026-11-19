import tennis_analytics


def test_package_has_version() -> None:
    assert isinstance(tennis_analytics.__version__, str)
    assert tennis_analytics.__version__
