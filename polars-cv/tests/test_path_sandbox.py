"""`allowed_roots`: what a path column is permitted to read.

A path column is data, and data can come from somewhere you do not control.
Every path-reading surface is therefore default-deny: without `allowed_roots`
it reads nothing and says how to allow something, and
`allowed_roots=["*"]` is the explicit opt-in to reading whatever the column
names — any local file, any reachable URL — which is right for your own paths
and wrong for anyone else's.

The mechanism lives in `fetch.rs`, the one stage both surfaces share, so these
tests exercise **both** of them against the same expectations. A sandbox
enforced on one entry point and not the other is not a sandbox; it is a
suggestion, and `.cv.read_bytes()` is the one that would have been forgotten
because it was added later.

The escape cases matter more than the happy path. A check written against the
literal string is defeated by `..`; one written against the resolved path but
compared with `str.startswith` is defeated by a sibling directory sharing the
prefix; one covering only local paths leaves `s3://` open. Each has its own
test below.
"""

from __future__ import annotations

import http.server
import io
import os
import posixpath
import threading
import urllib.parse
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from PIL import Image

from polars_cv import Pipeline
from tests._plan_view import source_of

from .conftest import plugin_required


@pytest.fixture
def tree(tmp_path: Path) -> dict[str, Path]:
    """An allowed directory, a secret one beside it, and a symlink between."""
    allowed = tmp_path / "allowed"
    secret = tmp_path / "secret"
    sibling = tmp_path / "allowed-evil"
    for d in (allowed, secret, sibling):
        d.mkdir()

    image = allowed / "ok.png"
    Image.fromarray(np.zeros((4, 4, 3), np.uint8)).save(image)
    Image.fromarray(np.zeros((4, 4, 3), np.uint8)).save(sibling / "evil.png")
    # The secret is a *valid image*, deliberately. If it were not, a leaked
    # read would still null on the `file_path` source because the decode
    # fails — and every escape test below would pass without a sandbox at
    # all. Mutation-testing a naive check is what surfaced that: three of six
    # escape cases were passing for the wrong reason.
    secret_image = secret / "secret.png"
    Image.fromarray(np.full((4, 4, 3), 255, np.uint8)).save(secret_image)
    (secret / "passwd.txt").write_bytes(b"TOPSECRET")

    escape = allowed / "escape.png"
    os.symlink(secret_image, escape)

    return {
        "allowed": allowed,
        "secret": secret,
        "sibling": sibling,
        "image": image,
        "secret_image": secret_image,
        "escape": escape,
    }


def _read_bytes(paths: list[str], **kwargs) -> pl.Series:
    """Read through the `.cv.read_bytes()` surface."""
    lf = pl.LazyFrame({"p": paths})
    return lf.select(b=pl.col("p").cv.read_bytes(on_error="null", **kwargs)).collect()[
        "b"
    ]


def _source(paths: list[str], **kwargs) -> pl.Series:
    """Read through the `file_path` source surface."""
    lf = pl.LazyFrame({"p": paths})
    pipe = Pipeline().source("file_path", on_error="null", **kwargs).cast("u8")
    return lf.select(o=pl.col("p").cv.pipe(pipe).sink("png")).collect()["o"]


def _header(paths: list[str], **kwargs) -> pl.Series:
    """Read through the header-only metadata surface (`.cv.width()` on paths)."""
    lf = pl.LazyFrame({"p": paths})
    return lf.select(w=pl.col("p").cv.width(on_error="null", **kwargs)).collect()["w"]


#: Every surface that reaches `fetch.rs`. Every expectation below is asserted
#: against each, because the whole design claim is that they share one
#: mechanism — a test that checked only one would pass while another leaked.
_SURFACES = {
    "read_bytes": _read_bytes,
    "file_path source": _source,
    "header metadata": _header,
}


# Replaces `test_unrestricted_by_default`, which pinned the open default as a
# compatibility promise. That default was removed deliberately (#171): an
# absent `allowed_roots` is now an error, not an unrestricted read.
@plugin_required
@pytest.mark.parametrize("surface", sorted(_SURFACES))
def test_an_absent_allowed_roots_is_refused_naming_the_option(tree, surface) -> None:
    """No `allowed_roots` reads nothing, and the error names how to read.

    Every surface here passes `on_error="null"`: the refusal is the call's
    error under that policy too, because a missing sandbox nulling every row
    would read as a column of unreadable files.
    """
    read = _SURFACES[surface]
    with pytest.raises(pl.exceptions.ComputeError) as excinfo:
        read([str(tree["image"])])
    message = str(excinfo.value)
    assert "allowed_roots" in message
    assert '["*"]' in message, "the message must show the explicit opt-in"
    assert "/srv/images" in message, "the message must show how to allow a root"


@plugin_required
@pytest.mark.parametrize("surface", sorted(_SURFACES))
@pytest.mark.parametrize(
    "url", ["s3://bucket/a.png", "gs://bucket/a.png", "https://example.com/a.png"]
)
def test_an_absent_allowed_roots_refuses_remote_urls_too(surface, url) -> None:
    """Absent `allowed_roots` denies remote URLs as it does local paths (#180):
    credentials are rarely scoped to one prefix, and http(s) has no credential
    boundary at all. The refusal comes before any fetch, and says how to allow
    the scheme."""
    with pytest.raises(pl.exceptions.ComputeError) as excinfo:
        _SURFACES[surface]([url])
    message = str(excinfo.value)
    assert "remote URLs" in message
    assert "s3://bucket/public/" in message, "the message must show a remote root"
    assert '["*"]' in message


@plugin_required
def test_an_absent_allowed_roots_is_refused_under_on_error_raise(tree) -> None:
    """The default `on_error="raise"` fails the same way."""
    lf = pl.LazyFrame({"p": [str(tree["image"])]})
    with pytest.raises(pl.exceptions.ComputeError, match="allowed_roots"):
        lf.select(b=pl.col("p").cv.read_bytes()).collect()
    with pytest.raises(pl.exceptions.ComputeError, match="allowed_roots"):
        lf.select(w=pl.col("p").cv.width()).collect()
    pipe = Pipeline().source("file_path")
    with pytest.raises(pl.exceptions.ComputeError, match="allowed_roots"):
        lf.select(o=pl.col("p").cv.pipe(pipe).sink("png")).collect()


@plugin_required
def test_the_auto_source_denies_a_path_column_but_not_a_binary_one(tree) -> None:
    """`source()` routes by dtype; only the path route needs a sandbox."""
    paths = pl.LazyFrame({"p": [str(tree["image"])]})
    pipe = Pipeline().source()
    with pytest.raises(pl.exceptions.ComputeError, match="allowed_roots"):
        paths.select(o=pl.col("p").cv.pipe(pipe).sink("png")).collect()

    blobs = pl.LazyFrame({"b": [tree["image"].read_bytes()]})
    assert (
        blobs.select(o=pl.col("b").cv.pipe(pipe).sink("png")).collect()["o"][0]
        is not None
    )

    allowed = Pipeline().source(allowed_roots=[str(tree["allowed"])])
    assert (
        paths.select(o=pl.col("p").cv.pipe(allowed).sink("png")).collect()["o"][0]
        is not None
    )


@plugin_required
@pytest.mark.parametrize("surface", sorted(_SURFACES))
def test_the_star_opt_in_reads_anywhere(tree, surface) -> None:
    """`allowed_roots=["*"]` is the spelled-out unrestricted read."""
    read = _SURFACES[surface]
    out = read([str(tree["image"]), str(tree["secret_image"])], allowed_roots=["*"])
    assert out[0] is not None and out[1] is not None


@plugin_required
@pytest.mark.parametrize("surface", sorted(_SURFACES))
@pytest.mark.parametrize(
    ("roots", "needle"),
    [([], "allowed_roots=[]"), (["*", "/srv"], "mixes")],
    ids=["empty", "star-with-roots"],
)
def test_a_list_that_is_not_a_policy_is_refused(tree, surface, roots, needle) -> None:
    """`[]` would allow nothing and `["*", root]` would make the root decoration:
    both are mistakes, so both fail instead of degrading to one of the policies
    they resemble."""
    read = _SURFACES[surface]
    with pytest.raises(pl.exceptions.ComputeError, match="allowed_roots") as excinfo:
        read([str(tree["image"])], allowed_roots=roots)
    assert needle in str(excinfo.value)


@plugin_required
@pytest.mark.parametrize("surface", sorted(_SURFACES))
def test_allows_inside_and_denies_outside(tree, surface) -> None:
    """The basic contract, on both surfaces."""
    read = _SURFACES[surface]
    out = read(
        [str(tree["image"]), str(tree["secret_image"])],
        allowed_roots=[str(tree["allowed"])],
    )
    assert out[0] is not None, "a path inside the root must be readable"
    assert out[1] is None, "a path outside every root must be refused"


@plugin_required
@pytest.mark.parametrize("surface", sorted(_SURFACES))
def test_traversal_out_of_the_root_is_refused(tree, surface) -> None:
    """`..` must be resolved, not compared as text.

    The escaping path literally contains the allowed root as a prefix, so any
    check that compares strings without resolving admits it.
    """
    read = _SURFACES[surface]
    escape = str(tree["allowed"] / ".." / "secret" / "secret.png")
    assert read([escape], allowed_roots=[str(tree["allowed"])])[0] is None


@plugin_required
@pytest.mark.parametrize("surface", sorted(_SURFACES))
def test_symlink_out_of_the_root_is_refused(tree, surface) -> None:
    """A symlink inside the root pointing out of it does not grant access.

    This is the case lexical normalization alone cannot catch: the path has no
    `..` and is textually inside the root. Only canonicalization sees it.
    """
    read = _SURFACES[surface]
    assert read([str(tree["escape"])], allowed_roots=[str(tree["allowed"])])[0] is None


@plugin_required
@pytest.mark.parametrize("surface", sorted(_SURFACES))
def test_sibling_directory_sharing_the_prefix_is_refused(tree, surface) -> None:
    """`/x/allowed` must not admit `/x/allowed-evil`.

    The classic prefix bug: `startswith` says yes, the filesystem says these
    are unrelated directories.
    """
    read = _SURFACES[surface]
    out = read(
        [str(tree["sibling"] / "evil.png")], allowed_roots=[str(tree["allowed"])]
    )
    assert out[0] is None


@plugin_required
@pytest.mark.parametrize("surface", sorted(_SURFACES))
def test_remote_paths_are_covered_by_the_same_list(tree, surface) -> None:
    """A local-only allowlist would leave every URL reachable.

    No network is touched: the refusal happens before the fetch, which is the
    property being asserted — a denied remote path must never become a request.
    """
    read = _SURFACES[surface]
    out = read(["s3://not-allowed/secret.png"], allowed_roots=[str(tree["allowed"])])
    assert out[0] is None


@plugin_required
@pytest.mark.parametrize("surface", sorted(_SURFACES))
def test_a_file_url_naming_a_host_is_refused(tree, surface, monkeypatch) -> None:
    """`file://host/abs/path` is no local file, under a policy or the opt-in.

    The check once read it as the *relative* path `host/abs/path` while the
    read opened `/abs/path`, so with the working directory inside a root
    (``allowed_roots=["."]``) any file on the machine was readable.
    """
    read = _SURFACES[surface]
    monkeypatch.chdir(tree["allowed"])
    escape = f"file://anyhost{tree['secret_image']}"
    assert read([escape], allowed_roots=["."])[0] is None
    assert read([escape], allowed_roots=["*"])[0] is None
    # The local forms still read, percent-encoding decoded.
    ok = f"file://{tree['image']}".replace("ok.png", "%6Fk.png")
    assert read([ok], allowed_roots=["."])[0] is not None


def _png(value: int) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.full((4, 4, 3), value, np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(scope="module")
def site():
    """An HTTP server with a `/public` tree and everything else private.

    It routes as servers do: on the path percent-decoded, `\\` taken for `/`,
    and dot segments resolved. So a URL that merely *spells* `/public/...`
    gets whatever it resolves to, which is what a sandbox has to judge.

    - under `/public`: an image, except
    - `/public/redirect?to=X`: a 302 to `X`;
    - `/public/loop`: a 302 to itself;
    - anything else: the secret image (also valid, so a leak decodes).

    Yields the base URL (`http://127.0.0.1:<port>`), the same server by
    another host name, and the list of request targets it has answered.
    """
    public, secret = _png(0), _png(255)
    seen: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            seen.append(self.path)
            raw, _, query = self.path.partition("?")
            routed = posixpath.normpath(urllib.parse.unquote(raw).replace("\\", "/"))
            to = None
            if routed == "/public/redirect":
                to = urllib.parse.parse_qs(query)["to"][0]
            elif routed == "/public/loop":
                to = "/public/loop"
            if to is not None:
                self.send_response(302)
                self.send_header("Location", to)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            body = public if routed.startswith("/public/") else secret
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    yield f"http://127.0.0.1:{port}", f"http://localhost:{port}", seen
    srv.shutdown()


#: URL spellings that start with the allowed root's text, or name its host,
#: and request something outside it. `{base}` is the allowed host, `{other}`
#: the same server under another name.
_HTTP_ESCAPES = [
    # Dot segments URL parsing resolves, however they are spelled.
    "{base}/public/../private/secret.png",
    "{base}/public/%2e%2e/private/secret.png",
    "{base}/public/%2E%2E/private/secret.png",
    "{base}/public/.%2e/private/secret.png",
    "{base}/public/%2e./private/secret.png",
    "{base}/public/.\t./private/secret.png",
    "{base}/public/..\\private/secret.png",
    "{base}/public\\..\\private\\secret.png",
    # Ones it does not, and a server that decodes before routing does.
    "{base}/public/..%2fprivate/secret.png",
    "{base}/public/%2e%2e%2fprivate%2fsecret.png",
    "{base}/public/..%5cprivate/secret.png",
    # Not the root's path or host.
    "{base}/public-private/secret.png",
    "{base}/publi",
    "{base}@{other_host}/public/ok.png",
    "{other}/public/ok.png",
]

#: Spellings of a location inside the root.
_HTTP_INSIDE = [
    "{base}/public/ok.png",
    "{base}/public/deep/er/ok.png?size=2#frag",
    "{base}/public/a%2Fb.png",
    "{base_upper}/public/ok.png",
]


def _http_case(template: str, site) -> tuple[str, list[str]]:
    base, other, _ = site
    url = template.format(
        base=base,
        other=other,
        other_host=other.removeprefix("http://"),
        base_upper=base.replace("http://", "HTTP://"),
    )
    return url, [f"{base}/public"]


@plugin_required
@pytest.mark.parametrize("surface", sorted(_SURFACES))
@pytest.mark.parametrize("template", _HTTP_ESCAPES)
def test_an_http_url_that_resolves_outside_the_root_is_refused(
    site, surface, template
) -> None:
    """An `http(s)://` path is judged as the URL that will be requested.

    Compared as text, each of these is inside `<base>/public/`; requested,
    each is somewhere else. A leak here is a non-null row: the server answers
    every path with a valid image.
    """
    url, roots = _http_case(template, site)
    assert _SURFACES[surface]([url], allowed_roots=roots)[0] is None, url


@plugin_required
@pytest.mark.parametrize("surface", sorted(_SURFACES))
@pytest.mark.parametrize("template", _HTTP_INSIDE)
def test_an_http_url_inside_the_root_reads_however_spelled(
    site, surface, template
) -> None:
    """The URL comparison admits what is inside: it is not a stricter prefix."""
    url, roots = _http_case(template, site)
    assert _SURFACES[surface]([url], allowed_roots=roots)[0] is not None, url


#: Where `/public/redirect` (inside the root) sends the read, and whether the
#: read may follow. `{base}`/`{other}` as above; `{tag}` makes the target
#: unique so the server's log can say whether it was ever requested.
_REDIRECTS = [
    ("/public/ok.png?{tag}", True),
    ("{base}/public/ok.png?{tag}", True),
    # Two hops, both inside.
    ("/public/redirect?to=/public/ok.png%3F{tag}", True),
    ("/private/secret.png?{tag}", False),
    ("{base}/private/secret.png?{tag}", False),
    ("/public/%2e%2e/private/secret.png?{tag}", False),
    ("/public/..%2fprivate/secret.png?{tag}", False),
    # Another host, though it serves the same path.
    ("{other}/public/ok.png?{tag}", False),
    ("//{other_host}/public/ok.png?{tag}", False),
    # Not http at all.
    ("file:///etc/passwd?{tag}", False),
]


@plugin_required
@pytest.mark.parametrize("surface", sorted(_SURFACES))
@pytest.mark.parametrize(("target", "followed"), _REDIRECTS)
def test_a_redirect_is_followed_only_inside_the_roots(
    site, surface, target, followed
) -> None:
    """A redirect is the server naming the next path, so the roots judge it.

    An allowed host could otherwise send a read anywhere: another host, a
    metadata endpoint, a part of itself the policy does not name. A refused
    redirect is never requested, like a refused path.
    """
    base, other, seen = site
    tag = f"case={surface.replace(' ', '-')}-{abs(hash(target))}"
    to = target.format(
        base=base, other=other, other_host=other.removeprefix("http://"), tag=tag
    )
    url = f"{base}/public/redirect?to={urllib.parse.quote(to, safe='')}"
    out = _SURFACES[surface]([url], allowed_roots=[f"{base}/public"])
    requested = any(tag in path and "redirect" not in path for path in seen)
    if followed:
        assert out[0] is not None, to
        assert requested, "the redirect was not followed"
    else:
        assert out[0] is None, to
        assert not requested, f"the refused redirect was requested: {seen}"


@plugin_required
@pytest.mark.parametrize("surface", sorted(_SURFACES))
def test_the_star_opt_in_follows_redirects_and_a_loop_ends(site, surface) -> None:
    """`["*"]` follows a redirect anywhere on http(s), as it reads anywhere;
    a redirect loop is an error under any policy, not a read that never ends."""
    base, other, _ = site
    read = _SURFACES[surface]
    to = urllib.parse.quote(f"{other}/private/secret.png", safe="")
    assert read([f"{base}/public/redirect?to={to}"], allowed_roots=["*"])[0] is not None
    assert read([f"{base}/public/loop"], allowed_roots=["*"])[0] is None
    assert read([f"{base}/public/loop"], allowed_roots=[f"{base}/public"])[0] is None


@plugin_required
def test_a_refused_redirect_names_its_target_and_the_way_to_allow_it(site) -> None:
    base, other, _ = site
    target = f"{other}/public/ok.png"
    url = f"{base}/public/redirect?to={urllib.parse.quote(target, safe='')}"
    lf = pl.LazyFrame({"p": [url]})
    with pytest.raises(pl.exceptions.ComputeError) as excinfo:
        lf.select(
            b=pl.col("p").cv.read_bytes(allowed_roots=[f"{base}/public"])
        ).collect()
    message = str(excinfo.value)
    assert "redirect" in message
    assert target in message, "the refused location must be named"
    assert "allowed_roots" in message


@plugin_required
@pytest.mark.parametrize("surface", sorted(_SURFACES))
@pytest.mark.parametrize(
    "root",
    ["http://user@127.0.0.1/public", "http://127.0.0.1/public?x=1"],
    ids=["credentials", "query"],
)
def test_an_http_root_that_is_not_a_location_is_refused(surface, root) -> None:
    """A root with credentials or a query names no location to compare with."""
    with pytest.raises(pl.exceptions.ComputeError, match="allowed_roots entry"):
        _SURFACES[surface](["http://127.0.0.1/public/a.png"], allowed_roots=[root])


@plugin_required
def test_denial_says_what_was_refused_and_what_would_pass(tree) -> None:
    """With `on_error="raise"` the refusal is actionable.

    A sandbox that fails with "could not read" trains people to widen it
    blindly; one that names the path and the configured roots does not.
    """
    lf = pl.LazyFrame({"p": [str(tree["secret"] / "passwd.txt")]})
    with pytest.raises(pl.exceptions.ComputeError) as excinfo:
        lf.select(
            b=pl.col("p").cv.read_bytes(allowed_roots=[str(tree["allowed"])])
        ).collect()
    message = str(excinfo.value)
    assert "is not permitted" in message
    assert str(tree["secret"]) in message, "the refused path must be named"
    assert "allowed_roots" in message, "the message must name the setting to change"


@plugin_required
def test_refusal_follows_on_error(tree) -> None:
    """A denial is an ordinary read failure as far as `on_error` is concerned.

    It nulls the row under `on_error="null"` and fails the query otherwise, so
    a mixed column of trusted and untrusted paths stays usable rather than
    forcing a choice between the sandbox and the query.
    """
    paths = [str(tree["image"]), str(tree["secret_image"])]
    roots = [str(tree["allowed"])]

    nulled = _read_bytes(paths, allowed_roots=roots)
    assert nulled[0] is not None and nulled[1] is None

    lf = pl.LazyFrame({"p": paths})
    with pytest.raises(pl.exceptions.ComputeError):
        lf.select(b=pl.col("p").cv.read_bytes(allowed_roots=roots)).collect()


def test_unset_allowed_roots_leaves_the_graph_json_unchanged() -> None:
    """A source without `allowed_roots` serializes without the key.

    `graph_json` is the compiled-graph cache key, so an always-emitted key —
    even `null` — would split the cache for every existing pipeline and change
    nothing else.
    """
    import json

    spec = json.loads(Pipeline().source("file_path")._to_json())["source"]
    assert "allowed_roots" not in spec

    restricted = json.loads(
        Pipeline().source("file_path", allowed_roots=["/srv/images"])._to_json()
    )["source"]
    assert restricted["allowed_roots"] == ["/srv/images"]


def test_allowed_roots_participates_in_source_identity() -> None:
    """Two sources differing only in their sandbox are not the same source.

    CSE groups nodes by their source's wire form. If the roots were left out of
    it, a restricted and an unrestricted source would collapse into one
    node and one of them would silently get the other's policy.
    """
    a = source_of(Pipeline().source("file_path", allowed_roots=["/srv/a"]))
    b = source_of(Pipeline().source("file_path", allowed_roots=["/srv/b"]))
    unrestricted = source_of(Pipeline().source("file_path"))

    assert a != b
    assert a != unrestricted
    assert hash(a) != hash(b)
