"""Start the local StegaLight web application."""

import argparse
import os

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(
        "decoder_api.app:app",
        host=args.host,
        port=args.port,
        proxy_headers=True,
        forwarded_allow_ips=os.getenv("STEGALIGHT_FORWARDED_ALLOW_IPS", "127.0.0.1"),
    )


if __name__ == "__main__":
    main()
