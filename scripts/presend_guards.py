#!/usr/bin/env python3
"""Ask every pre-send guard of send_to_ps.py about a file, and send nothing (#169).

``send_to_ps.py --dry-run`` skips most guards, so it cannot say whether a real send would be
refused. This runs the real send and stops it where its guards end: when it is about to mark its
first line as sent, which comes before the request. No request is made and no file is written.

    python scripts/presend_guards.py <results.jsonl> --endpoint https://<server>/ai/submitLabelsOnPano

The API key is read where send_to_ps.py reads it (the environment or ./.env), because one guard
refuses a key over plain http; it is never printed. Run this in the shell the send will run in.

Exit code 0: a send would start (or has nothing left to do). 1: it would be refused. 2: no such file.
"""
import argparse
import io
import os
import sys
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import requests  # noqa: E402

import send_to_ps  # noqa: E402

WOULD_SEND, REFUSED, NOTHING_LEFT = 'would send', 'refused', 'nothing left to send'


class _WouldWrite(BaseException):
    """Not an Exception, so no handler in send_to_ps can take it for a failed line."""


def ask_guards(path, endpoint, api_key=None):
    """(WOULD_SEND | REFUSED | NOTHING_LEFT, the refusal or '') for a plain send of `path` with
    `api_key`. FileNotFoundError without the file, which send_to_ps only prints a line about."""
    if not Path(path).is_file():
        raise FileNotFoundError(f'{path} does not exist')

    def stop_with(verdict):
        def stop(*_a, **_k):
            raise _WouldWrite(verdict)
        return stop
    # The last patch is only a second lock: the sidecar mark always comes before the request.
    with mock.patch.object(send_to_ps, 'open_sidecar', lambda _path: io.BytesIO()), \
            mock.patch.object(send_to_ps, 'append_to_sidecar', stop_with(WOULD_SEND)), \
            mock.patch.object(send_to_ps, 'write_submission_record', stop_with(NOTHING_LEFT)), \
            mock.patch.object(requests.sessions.Session, 'request', stop_with(WOULD_SEND)):
        try:
            send_to_ps.process_jsonl_file(str(path), endpoint, api_key)
        except _WouldWrite as e:
            return e.args[0], ''
        except ValueError as e:
            return REFUSED, str(e)
    return NOTHING_LEFT, ''


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('results')
    ap.add_argument('--endpoint', required=True)
    ap.add_argument('--api-key-env', default='PS_INTERNAL_API_KEY',
                    help="the variable holding the API key, as in send_to_ps.py")
    a = ap.parse_args(argv)
    try:
        verdict, why = ask_guards(a.results, a.endpoint, os.environ.get(a.api_key_env))
    except FileNotFoundError as e:
        ap.error(str(e))
    print(f'{verdict.upper()}{": " + why if why else ""}')
    return int(verdict == REFUSED)


if __name__ == '__main__':
    sys.exit(main())
