from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import torch
from PIL import Image


class TestDepthEstimator(unittest.TestCase):
    @patch("scripts.task2_road_hazard_lib.depth.AutoModelForDepthEstimation")
    @patch("scripts.task2_road_hazard_lib.depth.AutoImageProcessor")
    def test_infer_returns_full_resolution_float32_map(
        self,
        mock_processor_cls: MagicMock,
        mock_model_cls: MagicMock,
    ) -> None:
        from scripts.task2_road_hazard_lib.depth import DepthEstimator

        mock_processor = MagicMock()
        mock_processor.return_value = {"pixel_values": torch.zeros(1, 3, 518, 518)}
        mock_processor_cls.from_pretrained.return_value = mock_processor

        fake_output = MagicMock()
        fake_output.predicted_depth = torch.rand(1, 518, 518)
        mock_model = MagicMock(return_value=fake_output)
        mock_model.to.return_value = mock_model
        mock_model.eval.return_value = mock_model
        mock_model_cls.from_pretrained.return_value = mock_model

        estimator = DepthEstimator(device="cpu", dtype=torch.float32)
        image = Image.new("RGB", (640, 360))
        depth = estimator.infer(image)

        self.assertEqual(depth.shape, (360, 640))
        self.assertEqual(depth.dtype, np.float32)

    @patch("scripts.task2_road_hazard_lib.depth.AutoModelForDepthEstimation")
    @patch("scripts.task2_road_hazard_lib.depth.AutoImageProcessor")
    def test_model_loaded_with_configured_id(
        self,
        mock_processor_cls: MagicMock,
        mock_model_cls: MagicMock,
    ) -> None:
        from scripts.task2_road_hazard_lib.depth import DepthEstimator

        mock_model = MagicMock()
        mock_model.to.return_value = mock_model
        mock_model.eval.return_value = mock_model
        mock_model_cls.from_pretrained.return_value = mock_model
        mock_processor_cls.from_pretrained.return_value = MagicMock()

        DepthEstimator(device="cpu", model_id="some/custom-model", dtype=torch.float32)

        mock_processor_cls.from_pretrained.assert_called_once_with("some/custom-model")
        called_args, _ = mock_model_cls.from_pretrained.call_args
        self.assertEqual(called_args[0], "some/custom-model")


if __name__ == "__main__":
    unittest.main()
