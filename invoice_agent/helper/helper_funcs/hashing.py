import hashlib

def sha256_file(uploaded_file):
    h = hashlib.sha256()
    uploaded_file.stream.seek(0)
    for chunk in iter(lambda: uploaded_file.stream.read(8192), b""):
        h.update(chunk)
    uploaded_file.stream.seek(0)
    return h.hexdigest()