"""
Audio Ducking Utility for macOS
Uses osascript to lower and restore system volume.
"""

import subprocess
import logging
from typing import Optional

logger = logging.getLogger(__name__)


class AudioDucker:
    """Manages ducking and restoring system volume on macOS."""

    def __init__(self, duck_level: int = 20):
        self.duck_level = duck_level
        self.original_volume: Optional[int] = None
        self.is_ducked = False
        logger.info("Audio Ducker initialized")

    def _run_script(self, script: str) -> Optional[str]:
        """Run an AppleScript command."""
        try:
            result = subprocess.run(
                ['osascript', '-e', script],
                capture_output=True,
                text=True,
                check=True
            )
            return result.stdout.strip()
        except Exception as e:
            logger.error(f"Failed to run osascript: {e}")
            return None

    def duck(self):
        """Lower the system volume."""
        if self.is_ducked:
            return  # Already ducked

        # Get and save the current volume
        current_vol_str = self._run_script("output volume of (get volume settings)")

        if current_vol_str and current_vol_str.isdigit():
            self.original_volume = int(current_vol_str)

            # Set the new, lower volume
            if self._run_script(f"set volume output volume {self.duck_level}") is not None:
                self.is_ducked = True
                logger.info(f"Audio ducked from {self.original_volume} to {self.duck_level}")
        else:
            logger.warning(f"Could not get current volume. Received: '{current_vol_str}'")

    def restore(self):
        """Restore the system volume to its original level."""
        if not self.is_ducked:
            return  # Not currently ducked

        if self.original_volume is not None:
            if self._run_script(f"set volume output volume {self.original_volume}") is not None:
                logger.info(f"Audio restored to {self.original_volume}")
                self.is_ducked = False
                self.original_volume = None
        else:
            logger.warning("No original volume saved, cannot restore.")
            self.is_ducked = False