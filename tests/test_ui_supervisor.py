

def test_control_server_ignores_a_client_that_hung_up(capsys):
    from localcode.ui.supervisor import ControlServer
    server = ControlServer.__new__(ControlServer)
    for exc in (BrokenPipeError(32, "Broken pipe"), ConnectionResetError(54, "reset")):
        try:
            raise exc
        except OSError:
            server.handle_error(None, ("127.0.0.1", 1))
    assert capsys.readouterr().err == ""
    try:
        raise ValueError("real bug")
    except ValueError:
        server.handle_error(None, ("127.0.0.1", 1))
    assert "real bug" in capsys.readouterr().err
