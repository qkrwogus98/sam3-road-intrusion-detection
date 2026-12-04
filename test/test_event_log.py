# test/test_event_log.py
import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from task2_road_hazard_lib.event_log import (
    EventLog,
    format_event_line,
    iter_detection_events,
)


class TestEventLog(unittest.TestCase):
    def test_format_event_line(self):
        dt = datetime(2026, 5, 31, 14, 6, 21, 967000)
        line = format_event_line(
            dt, "20260531_140621_967", "frame_03", "road_rock",
            0.82, [812.4, 440.1, 905.9, 521.0], 5, "NEW", 0.0,
        )
        self.assertIn("2026-05-31 14:06:21.967", line)
        self.assertIn("clip=20260531_140621_967 frame=frame_03", line)
        self.assertIn("road_rock score=0.82 bbox=[812,440,905,521]", line)
        self.assertIn("track_id=5 NEW dwell=0.0s", line)

    def test_format_event_line_missing_track(self):
        dt = datetime(2026, 5, 31, 14, 6, 21, 967000)
        line = format_event_line(
            dt, "c", "frame_00", "road_water", 0.5, [0, 0, 1, 1], None, "SEEN", None,
        )
        self.assertIn("track_id=? SEEN dwell=n/a", line)

    def test_iter_detection_events_status(self):
        hazard_results = {
            "road_rock": [
                {"track_id": 5, "score": 0.8, "box": [0, 0, 1, 1]},
                {"track_id": 6, "score": 0.7, "box": [0, 0, 1, 1]},
            ]
        }
        summary = {
            "new_track_ids": [5],
            "active_tracks": [
                {"track_id": 5, "dwell_sec": 0.0},
                {"track_id": 6, "dwell_sec": 12.0},
            ],
        }
        events = iter_detection_events(hazard_results, summary)
        statuses = {e[1]["track_id"]: e[2] for e in events}
        dwells = {e[1]["track_id"]: e[3] for e in events}
        self.assertEqual(statuses[5], "NEW")
        self.assertEqual(statuses[6], "SEEN")
        self.assertEqual(dwells[6], 12.0)

    def test_log_frame_writes_both_files(self):
        with tempfile.TemporaryDirectory() as d:
            log = EventLog(Path(d))
            dt = datetime(2026, 5, 31, 14, 6, 21, 967000)
            hazard_results = {
                "road_rock": [{"track_id": 5, "score": 0.82, "box": [812, 440, 905, 521]}]
            }
            summary = {"new_track_ids": [5],
                       "active_tracks": [{"track_id": 5, "dwell_sec": 0.0}]}
            result_data = {"frame_index": 3, "hazard_counts": {"road_rock": 1}}
            log.log_frame(dt, "20260531_140621_967", "frame_03",
                          result_data, hazard_results, summary)
            log.close()
            events_txt = (Path(d) / "events.log").read_text()
            self.assertIn("track_id=5 NEW", events_txt)
            jsonl = (Path(d) / "detections.jsonl").read_text().strip()
            self.assertEqual(json.loads(jsonl)["frame_index"], 3)


if __name__ == "__main__":
    unittest.main()
