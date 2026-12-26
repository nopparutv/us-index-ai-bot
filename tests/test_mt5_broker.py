import sys
from types import SimpleNamespace

import pytest

from bot import mt5_broker


def fake(server, calls):
    return SimpleNamespace(ACCOUNT_TRADE_MODE_DEMO=0, initialize=lambda *a: calls.append(a) or True,
                           shutdown=lambda: calls.append("shutdown"), last_error=lambda: None,
                           account_info=lambda: SimpleNamespace(server=server, trade_mode=0))


def test_uses_pepperstone_terminal(monkeypatch, tmp_path):
    calls, exe = [], tmp_path / "terminal64.exe"
    exe.touch()
    monkeypatch.setitem(sys.modules, "MetaTrader5", fake("Pepperstone-Demo", calls))
    monkeypatch.setattr(mt5_broker, "TERMINAL", str(exe))
    mt5_broker.MT5Broker("ny7")
    assert calls == [(str(exe),)]


def test_stops_on_another_broker(monkeypatch):
    calls = []
    monkeypatch.setitem(sys.modules, "MetaTrader5", fake("OANDA_Global-Demo-1", calls))
    with pytest.raises(RuntimeError, match="OANDA_Global"):
        mt5_broker.MT5Broker("ny7")
    assert calls[-1] == "shutdown"
