# Desktop local model discovery

The Models page now scans existing LM Studio, Hugging Face and Ollama locations,
including explicit HF_HUB_CACHE, HF_HOME and OLLAMA_MODELS overrides. A native
folder picker adds up to sixteen custom folders, persisted separately from the
Runner profile. Stop scanning removes a location from discovery, preserving its
files. Paths remain local and are not uploaded.

Discovery reads four-byte GGUF headers, including extensionless blobs. It does
not infer exact artifact identity, publisher, quantization, compatibility or fit
from names. Files are read-only. The existing local engine check can select a
discovered file; execution checks its regular-file type and GGUF header again.
This diagnostic does not create a comparable chart point.

Scans cap depth at eight, entries at 20,000 and returned files at 500. Directory
symlinks are never traversed; file symlinks must resolve inside the selected
root. Canonical files and directories are deduplicated. Partial or unreadable
scans are reported. Unix nonblocking file open and handle metadata validation
reject raced FIFOs without waiting for a writer.
