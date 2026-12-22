"""
capture.py -- UTC-aligned slot capture for any mode (slot length from the mode spec).

Same job as ft8_receiver.FT8BlockReceiver, minus the built-in weakmon decode: decoding now
happens in the analysis workers (slot_pipeline.process_slot) so the capture loop only records.
"""

import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "weakmon"))
import weakaudio  # noqa: E402


class SlotReceiver:
    def __init__(self, card_desc, sample_rate=12000, slot_s=15.0, stall_timeout=30.0):
        self.sample_rate = sample_rate
        self.slot_s = float(slot_s)
        self.stall_timeout = stall_timeout
        self.audio_stream = weakaudio.new(card_desc, sample_rate)
        self.has_iq = hasattr(self.audio_stream, "read_iq")

    def start_check(self, seconds=10.0):
        """Read the source for a few seconds and report what arrives (catches a dead connection
        immediately instead of after a whole slot). Returns once data has flowed for 'seconds'."""
        t0 = time.time()
        n_a = n_i = 0
        while time.time() - t0 < seconds:
            b, _ = self.audio_stream.read()
            n_a += len(b)
            if self.has_iq:
                ib, _ = self.audio_stream.read_iq()
                n_i += len(ib)
            time.sleep(0.01)
        el = time.time() - t0
        return {"audio_samples_per_s": n_a / el, "iq_samples_per_s": n_i / el, "has_iq": self.has_iq}

    def _wait_until_next_slot(self, target=None):
        now = time.time()
        if target is None:
            wait = self.slot_s - (now % self.slot_s)
            if wait < 0.05:
                wait += self.slot_s
            target = now + wait
        wait = target - now
        print("[%s] waiting %.0f s for the next %.0f s slot boundary (%s UTC)" % (
            time.strftime("%H:%M:%S", time.gmtime(now)), wait, self.slot_s,
            time.strftime("%H:%M:%S", time.gmtime(target))), flush=True)
        if hasattr(self.audio_stream, "flush") and wait > 1.0:
            self.audio_stream.flush()
        while time.time() < target:          # keep draining so buffers do not overflow
            self.audio_stream.read()
            if self.has_iq:
                self.audio_stream.read_iq()
            time.sleep(0.001)
        return math.floor(target / self.slot_s) * self.slot_s

    def _resume_from_carry(self):
        """Back-to-back slots: the previous capture finished a moment after this slot's boundary,
        and the samples it read past its own end are this slot's start. Re-anchor them to the wall
        clock (the source's true rate is not exactly 12000/s, so counting samples alone would drift
        against UTC over hours). Returns (slot_start, audio_list, iq_list, n_audio) or None, in
        which case the caller waits for the next boundary as before."""
        carry = getattr(self, "_carry", None)
        self._carry = None
        if carry is None:
            return None
        a_c, i_c, t_c = carry
        boundary = round(t_c / self.slot_s) * self.slot_s
        late = t_c - boundary                         # seconds of this slot already elapsed
        if -min(5.0, 0.1 * self.slot_s) < late < 0:
            # source runs slightly fast: the previous slot ended just BEFORE this boundary.
            # The carry is all pre-boundary, and so are the first -late seconds of what arrives
            # next: drop exactly that many samples rather than relying on wall-clock reads.
            self._drop = int(round(-late * self.sample_rate))
            return boundary, [], [], 0
        need = int(round(late * self.sample_rate))     # samples that should be in hand
        grace = min(5.0, 0.1 * self.slot_s)
        if late > grace or need > len(a_c) + int(0.25 * self.sample_rate):
            return None                               # too late or a gap: resync at the next boundary
        def trim(x):
            x = x[len(x) - need:] if need <= len(x) else np.concatenate([np.zeros(need - len(x), x.dtype), x])
            return [x] if len(x) else []
        a_l = trim(a_c)
        i_l = trim(i_c) if i_c is not None else []
        return boundary, a_l, i_l, need

    def capture_slot(self):
        """Record one slot, starting at the next UTC slot boundary -- or at the boundary just passed
        when the previous slot ended there (consecutive slots are not skipped). Returns
        (audio, iq, slot_start_utc); iq is None if the source has no raw IQ stream."""
        resumed = self._resume_from_carry()
        if resumed is not None:
            slot_start, a_list, i_list, n_a = resumed
            a_list, i_list = list(a_list), list(i_list)
        else:
            slot_start = self._wait_until_next_slot()
            a_list, i_list, n_a = [], [], 0
        target = int(self.sample_rate * self.slot_s)
        last_progress = time.time()
        last_report = time.time()
        print("[%s] recording slot %s (%.0f s)" % (
            time.strftime("%H:%M:%S", time.gmtime()), time.strftime("%H:%M:%S", time.gmtime(slot_start)),
            self.slot_s), flush=True)
        drop_a = drop_i = getattr(self, "_drop", 0)
        self._drop = 0
        while n_a < target:
            if self.slot_s > 20 and time.time() - last_report > 30:
                print("    %d/%d samples (%.0f%%)" % (n_a, target, 100.0 * n_a / target), flush=True)
                last_report = time.time()
            buf, _ = self.audio_stream.read()
            if drop_a and len(buf):
                k = min(drop_a, len(buf)); buf = buf[k:]; drop_a -= k
                last_progress = time.time()
            if len(buf):
                a_list.append(buf)
                n_a += len(buf)
                last_progress = time.time()
            if self.has_iq:
                ib, _ = self.audio_stream.read_iq()
                if drop_i and len(ib):
                    k = min(drop_i, len(ib)); ib = ib[k:]; drop_i -= k
                if len(ib):
                    i_list.append(ib)
                    last_progress = time.time()
            if time.time() - last_progress > self.stall_timeout:
                raise RuntimeError("no samples for %.0f s (%d/%d collected): source stalled"
                                   % (self.stall_timeout, n_a, target))
            time.sleep(0.005)       # do not spin a core while waiting for the next block
        t_end = time.time()
        a_all = np.concatenate(a_list)
        i_all = np.concatenate(i_list) if (self.has_iq and i_list) else None
        # what was read past this slot's end belongs to the next slot (see _resume_from_carry)
        self._carry = (a_all[target:], i_all[target:] if i_all is not None else None, t_end)
        audio = a_all[:target]
        iq = None
        if self.has_iq:
            iq = i_all[:target] if i_all is not None else np.zeros(0, dtype=np.complex64)
            if len(iq) < target:
                iq = np.pad(iq, (0, target - len(iq)))
        return audio, iq, slot_start
