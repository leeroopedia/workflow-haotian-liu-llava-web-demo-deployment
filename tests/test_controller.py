"""Tests for the controller component."""

import pytest
from src.controller.controller import Controller, DispatchMethod


class TestDispatchMethod:
    def test_from_str_lottery(self):
        assert DispatchMethod.from_str("lottery") == DispatchMethod.LOTTERY

    def test_from_str_shortest_queue(self):
        assert DispatchMethod.from_str("shortest_queue") == DispatchMethod.SHORTEST_QUEUE

    def test_from_str_invalid(self):
        with pytest.raises(ValueError):
            DispatchMethod.from_str("invalid_method")


class TestController:
    def test_init(self):
        ctrl = Controller("shortest_queue")
        assert ctrl.dispatch_method == DispatchMethod.SHORTEST_QUEUE
        assert ctrl.worker_info == {}

    def test_list_models_empty(self):
        ctrl = Controller("shortest_queue")
        assert ctrl.list_models() == []

    def test_get_worker_address_no_workers(self):
        ctrl = Controller("shortest_queue")
        assert ctrl.get_worker_address("some-model") == ""

    def test_receive_heart_beat_unknown_worker(self):
        ctrl = Controller("shortest_queue")
        assert ctrl.receive_heart_beat("http://unknown:1234", 0) is False

    def test_remove_stale_workers_empty(self):
        ctrl = Controller("shortest_queue")
        ctrl.remove_stale_workers_by_expiration()
        assert ctrl.worker_info == {}
