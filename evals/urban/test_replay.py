"""Use a virtual clock to exercise lag and catch-up without hardware or sleeps."""
import numpy as np
import pytest

from tools.urban_lab import video


@pytest.mark.parametrize('offline,rate', [(False, 0), (False, -1), (False, np.inf),
                                          (False, np.nan), (True, 10)])
def test_invalid_schedule(tmp_path, offline, rate):
    with pytest.raises(ValueError, match='Replay rate'):
        video.process([], tmp_path / 'out', offline, rate)


def test_lag_and_recovery(tmp_path, monkeypatch):
    clock = [0.]
    monkeypatch.setattr(video, 'perf_counter', lambda: clock[0])
    monkeypatch.setattr(video, 'sleep', lambda dt: clock.__setitem__(0, clock[0] + dt))
    starts = []

    def source():
        for i, delay in enumerate([.12, .01, .02]):
            starts.append(clock[0])
            clock[0] += delay
            yield np.zeros((180, 320, 3), 'B'), i * .5

    result = video.process(source(), tmp_path / 'replay', False, 10)
    assert starts == pytest.approx([0., .12, .2])
    assert result['schedule']['missed'] == 1
    assert [r['time_s'] for r in result['frames']] == [0., .5, 1.]
    assert [r['response_ms'] for r in result['frames']] == pytest.approx([120, 30, 20])
    assert [r['with_decode_ms'] for r in result['frames']] == pytest.approx([120, 10, 20])
    assert not result['downstream_allowed']
