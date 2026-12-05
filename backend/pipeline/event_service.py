"""Rule-based safety event detection layer consuming pose estimation results.

IMPORTANT:
    The default rules included here are clearly documented placeholder rules
    designed to demonstrate the modular rule-engine architecture. They must not
    be interpreted as clinically or industrially validated safety classifiers
    until connected to a trained pose model and site-specific safety criteria.
"""

from __future__ import annotations

import logging
import uuid
from abc import ABC, abstractmethod
from typing import Any

from backend.schemas import FramePoseResult, PoseDetection, SafetyEvent

logger = logging.getLogger("safesite.pipeline.event_service")


class SafetyRule(ABC):
    """Base class for modular safety event detection rules."""

    @property
    @abstractmethod
    def rule_name(self) -> str:
        """Unique identifier for the rule."""

    @abstractmethod
    def evaluate(
        self,
        frame_result: FramePoseResult,
        context: dict[str, Any],
    ) -> list[SafetyEvent]:
        """Evaluate a single frame's pose results and return any triggered events."""


class WorkerActivityPlaceholderRule(SafetyRule):
    """Placeholder rule that records periodic worker-presence monitoring events."""

    def __init__(self, cooldown_seconds: float = 2.0) -> None:
        self._cooldown_seconds = cooldown_seconds

    @property
    def rule_name(self) -> str:
        return "worker_activity_placeholder"

    def evaluate(
        self,
        frame_result: FramePoseResult,
        context: dict[str, Any],
    ) -> list[SafetyEvent]:
        if not frame_result.pose_detected or not frame_result.poses:
            return []

        last_ts = context.get("last_activity_ts", -float("inf"))
        if (frame_result.timestamp_seconds - last_ts) < self._cooldown_seconds:
            return []

        context["last_activity_ts"] = frame_result.timestamp_seconds
        avg_conf = sum(p.confidence for p in frame_result.poses) / len(frame_result.poses)
        return [
            SafetyEvent(
                event_id=str(uuid.uuid4())[:8],
                timestamp_seconds=frame_result.timestamp_seconds,
                frame_index=frame_result.frame_index,
                event_type="worker_pose_detected",
                confidence=round(avg_conf, 3),
                description=(
                    f"[Placeholder Rule] Detected {len(frame_result.poses)} "
                    "pose candidate(s) for safety monitoring."
                ),
                severity="info",
                metadata={
                    "rule": self.rule_name,
                    "person_count": len(frame_result.poses),
                    "placeholder": True,
                },
            )
        ]


class HorizontalPosturePlaceholderRule(SafetyRule):
    """Placeholder rule flagging wide/horizontal bounding boxes for human review.

    NOTE: A wide bounding box (width > height * aspect_ratio_threshold) is only
    a geometric heuristic and does NOT prove a fall or unsafe posture.
    """

    def __init__(
        self, aspect_ratio_threshold: float = 1.35, cooldown_seconds: float = 3.0
    ) -> None:
        self._aspect_ratio_threshold = aspect_ratio_threshold
        self._cooldown_seconds = cooldown_seconds

    @property
    def rule_name(self) -> str:
        return "horizontal_posture_placeholder"

    def evaluate(
        self,
        frame_result: FramePoseResult,
        context: dict[str, Any],
    ) -> list[SafetyEvent]:
        if not frame_result.pose_detected:
            return []

        events: list[SafetyEvent] = []
        last_ts = context.get("last_posture_ts", -float("inf"))
        if (frame_result.timestamp_seconds - last_ts) < self._cooldown_seconds:
            return events

        for pose in frame_result.poses:
            x1, y1, x2, y2 = pose.bbox
            width = max(1, x2 - x1)
            height = max(1, y2 - y1)
            aspect_ratio = width / height

            if aspect_ratio >= self._aspect_ratio_threshold:
                context["last_posture_ts"] = frame_result.timestamp_seconds
                events.append(
                    SafetyEvent(
                        event_id=str(uuid.uuid4())[:8],
                        timestamp_seconds=frame_result.timestamp_seconds,
                        frame_index=frame_result.frame_index,
                        event_type="posture_review_candidate",
                        confidence=round(min(0.95, pose.confidence * 0.85), 3),
                        description=(
                            "[Placeholder Rule] Horizontal bounding-box aspect ratio "
                            f"({aspect_ratio:.2f}) detected; flagged for human review."
                        ),
                        severity="warning",
                        metadata={
                            "rule": self.rule_name,
                            "person_id": pose.person_id,
                            "aspect_ratio": round(aspect_ratio, 3),
                            "placeholder": True,
                        },
                    )
                )
                break

        return events


class LowKeypointConfidencePlaceholderRule(SafetyRule):
    """Placeholder rule flagging low-confidence pose detections (possible occlusion)."""

    def __init__(
        self, min_avg_confidence: float = 0.5, cooldown_seconds: float = 3.0
    ) -> None:
        self._min_avg_confidence = min_avg_confidence
        self._cooldown_seconds = cooldown_seconds

    @property
    def rule_name(self) -> str:
        return "low_keypoint_confidence_placeholder"

    def evaluate(
        self,
        frame_result: FramePoseResult,
        context: dict[str, Any],
    ) -> list[SafetyEvent]:
        if not frame_result.pose_detected:
            return []

        last_ts = context.get("last_low_conf_ts", -float("inf"))
        if (frame_result.timestamp_seconds - last_ts) < self._cooldown_seconds:
            return []

        for pose in frame_result.poses:
            avg_kp_conf = self._average_keypoint_confidence(pose)
            if avg_kp_conf < self._min_avg_confidence:
                context["last_low_conf_ts"] = frame_result.timestamp_seconds
                return [
                    SafetyEvent(
                        event_id=str(uuid.uuid4())[:8],
                        timestamp_seconds=frame_result.timestamp_seconds,
                        frame_index=frame_result.frame_index,
                        event_type="low_visibility_pose",
                        confidence=round(1.0 - avg_kp_conf, 3),
                        description=(
                            "[Placeholder Rule] Low average keypoint confidence "
                            f"({avg_kp_conf:.2f}); possible occlusion or poor visibility."
                        ),
                        severity="warning",
                        metadata={
                            "rule": self.rule_name,
                            "person_id": pose.person_id,
                            "avg_keypoint_confidence": round(avg_kp_conf, 3),
                            "placeholder": True,
                        },
                    )
                ]
        return []

    @staticmethod
    def _average_keypoint_confidence(pose: PoseDetection) -> float:
        if not pose.keypoints:
            return pose.confidence
        return sum(kp.confidence for kp in pose.keypoints) / len(pose.keypoints)


class EventDetectionService:
    """Modular rule-based safety event detector."""

    def __init__(self, rules: list[SafetyRule] | None = None) -> None:
        self.rules: list[SafetyRule] = (
            list(rules)
            if rules is not None
            else [
                WorkerActivityPlaceholderRule(),
                HorizontalPosturePlaceholderRule(),
                LowKeypointConfidencePlaceholderRule(),
            ]
        )
        self._context: dict[str, Any] = {}

    @property
    def name(self) -> str:
        rule_names = ", ".join(rule.rule_name for rule in self.rules)
        return f"RuleBasedEventDetector([{rule_names}])"

    def register_rule(self, rule: SafetyRule) -> None:
        """Add an additional safety rule at runtime."""
        self.rules.append(rule)

    def reset(self) -> None:
        """Reset stateful cooldown context before processing a new video."""
        self._context.clear()

    def process_frame(self, frame_result: FramePoseResult) -> list[SafetyEvent]:
        """Run all configured rules against a single frame's pose result."""
        triggered: list[SafetyEvent] = []
        for rule in self.rules:
            triggered.extend(rule.evaluate(frame_result, self._context))
        return triggered
