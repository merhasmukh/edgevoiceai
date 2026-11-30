# Audio & Hardware Reference

This section documents audio device enumeration, cross-platform microphone capture (`MicrophoneStream`), non-blocking speaker playback (`AudioPlayer`), voice activity detection (`VoiceActivityDetector`), and pre-recorded media playback (`MediaAudioPlayer`).

---

## Quick Usage Examples

### Listing & Selecting Audio Devices

Discover connected microphones/speakers and pass a device index or substring match into `VoiceConfig`:

```python
from edgevoiceai import AudioDeviceManager, VoiceAgent, VoiceConfig

for dev in AudioDeviceManager.list_devices():
    print(f"[{dev.index}] {dev.name} (in={dev.max_input_channels}, out={dev.max_output_channels})")

agent = VoiceAgent(
    config=VoiceConfig(
        input_device="USB",       # fuzzy substring match or integer index
        output_device=None,       # use system default output
    )
)
```

### Calibrating VAD & Barge-In Thresholds

Use `VADConfig` and `VoiceActivityDetector` to tune silence gating and interruption sensitivity for quiet headsets vs. noisy kiosks:

```python
from edgevoiceai import VADConfig, VoiceActivityDetector, compute_rms

vad = VoiceActivityDetector(
    VADConfig(
        noise_gate_threshold=250,
        ai_interrupt_threshold=2800,
        hang_frames=15,
        streak_trigger=4,
    )
)

# Inside an audio frame loop (16-bit mono PCM bytes):
# should_stream, frames_to_send = vad.process_chunk(pcm_chunk)
# rms = compute_rms(pcm_chunk)
```

---

## AudioDeviceManager

::: edgevoiceai.audio.device
    options:
      show_root_heading: true
      members:
        - AudioDeviceManager
        - AudioDeviceInfo

---

## MicrophoneStream

::: edgevoiceai.audio.stream
    options:
      show_root_heading: true
      members:
        - MicrophoneStream

---

## AudioPlayer

::: edgevoiceai.audio.player
    options:
      show_root_heading: true
      members:
        - AudioPlayer

---

## Voice Activity Detection (VAD)

::: edgevoiceai.audio.vad
    options:
      show_root_heading: true
      members:
        - VADConfig
        - VoiceActivityDetector
        - compute_rms

---

## MediaAudioPlayer

::: edgevoiceai.audio.media
    options:
      show_root_heading: true
      members:
        - MediaAudioPlayer
