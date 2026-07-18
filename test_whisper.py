from faster_whisper import WhisperModel

model = WhisperModel("base", device="cpu", compute_type="int8")
segments, info = model.transcribe("sample_audio.m4a")

text = " ".join([segment.text for segment in segments])
print("Transcribed text:")
print(text)
