import ssl
import urllib.request

try:
    import certifi
except ImportError:
    print("Tip: if you get certificate errors, run: pip install certifi")
else:
    context = ssl.create_default_context(cafile=certifi.where())
    urllib.request.install_opener(urllib.request.build_opener(urllib.request.HTTPSHandler(context=context)))
