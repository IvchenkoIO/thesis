import base64


## for images and pdf to pass to orchestrator
def encode_file(pdf_path):
    with open(pdf_path, "rb") as pdf_file:
        return base64.b64encode(pdf_file.read()).decode('utf-8')

