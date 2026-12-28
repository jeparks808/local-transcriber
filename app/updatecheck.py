"""Update check: is there a newer version of this app on GitHub?

The author's other desktop apps share this file, so it supports a kind of install that Local
Transcriber does not use.

It only needs Python and git.

How it stays light and out of the way:
- It runs in a background thread and starts a little after the app, so it never delays opening.
- One check is a single `git ls-remote` (a few hundred bytes). A private repo works too, through
  this computer's own git login; it never shows a login prompt.
- Every git call has a timeout. Offline, the check fails quietly and the app keeps working.
- While offline it sleeps until Windows reports a network change (NotifyAddrChange: no CPU
  while waiting), then checks again. On other systems it retries every 30 minutes.
- Online, an app that stays open checks again once a day.

Two kinds of install:
- git: the app runs from a clone of its repo (Local Transcriber). Updating is a fast-forward of
  the clone. It's only offered on branch main with no unpushed commits, so a work-in-progress
  checkout is never touched.
- copy: the app runs from a plain folder. The repo's clone is named
  in `update-source.txt` in that folder, and `windows/install-files.txt` in the repo lists which
  repo files the folder holds. Only a change to one of those files counts as an update, so a
  change to the iPad or Linux side doesn't bother Windows. Updating copies the new files in
  (the old ones go to `backup-previous`). The clone itself is not changed.
"""
import fnmatch
import os
import shutil
import stat
import subprocess
import sys
import threading
import time
import uuid

WINDOWS = sys.platform == "win32"
NO_WINDOW = 0x08000000 if WINDOWS else 0  # CREATE_NO_WINDOW: no console flash under pythonw
BRANCH = "main"
QUICK_TIMEOUT = 20        # s: ls-remote and other small git calls
FETCH_TIMEOUT = 120       # s: downloading the new commits
FIRST_DELAY = 20          # s after start, so the app's own startup has the machine to itself
RECHECK = 24 * 3600       # s: online, check again once a day
OFFLINE_FALLBACK = 6 * 3600 if WINDOWS else 1800  # s: offline, retry even without a network event
SETTLE = 15               # s after a network change before checking (DNS, Wi-Fi login)
MANIFEST = "windows/install-files.txt"
SOURCE_FILE = "update-source.txt"


class Update:
    """A newer version is available. `summary` is a few lines for the prompt."""

    def __init__(self, sha, summary, files):
        self.sha = sha
        self.summary = summary
        self.files = files        # copy mode: repo paths that differ; git mode: changed paths

    def __repr__(self):
        return "Update(%s, %d files)" % (self.sha[:7], len(self.files))


class UpdateError(Exception):
    pass


def _git_exe():
    found = shutil.which("git")
    if not found and WINDOWS:
        for cand in (os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "Git", "cmd", "git.exe"),
                     os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "Git", "cmd", "git.exe")):
            if os.path.exists(cand):
                return cand
    return found


def git(repo, *args, timeout=None, binary=False, input=None):
    timeout = timeout or QUICK_TIMEOUT
    exe = _git_exe()
    if not exe:
        raise UpdateError("git isn't installed")
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="never", LC_ALL="C")
    cmd = [exe, "-C", repo, "-c", "credential.interactive=never",
           "-c", "http.lowSpeedLimit=1000", "-c", "http.lowSpeedTime=20"] + list(args)  # give up on a stalled download
    try:
        p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL if input is None else subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             env=env, creationflags=NO_WINDOW, start_new_session=not WINDOWS)
    except OSError as e:
        raise UpdateError("git couldn't run: %s" % e)
    try:
        out, err = p.communicate(input=input, timeout=timeout)
    except subprocess.TimeoutExpired:
        # git hands network work to helpers (git-remote-https, the credential manager) that keep the
        # pipes open, so stopping git alone isn't enough: stop the whole tree, then stop waiting.
        _kill_tree(p)
        try:
            p.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        raise UpdateError("git %s timed out after %d s" % (args[0], timeout))
    if p.returncode != 0:
        raise UpdateError("git %s: %s" % (args[0], err.decode("utf-8", "replace").strip()[-300:]))
    return out if binary else out.decode("utf-8", "replace").strip()


def _kill_tree(p):
    try:
        if WINDOWS:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], stdin=subprocess.DEVNULL,
                           capture_output=True, timeout=10, creationflags=NO_WINDOW)
        else:
            import signal
            os.killpg(p.pid, signal.SIGKILL)
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        p.kill()
    except OSError:
        pass


def _same(a, b):
    return a.replace(b"\r\n", b"\n") == b.replace(b"\r\n", b"\n")


def _read(path):
    """The file's bytes, or None if it doesn't exist."""
    try:
        with open(path, "rb") as f:
            return f.read()
    except FileNotFoundError:
        return None


def _replace(src, dst, expected=None):
    """os.replace that keeps trying for 2 s, since antivirus often opens a file right after it's written.
    With `expected`, a one-item list, it stops if dst no longer holds those bytes (None: doesn't exist)."""
    for wait in [0.2] * 10 + [None]:
        if expected and _read(dst) != expected[0]:
            raise OSError("it was changed during the update")
        try:
            return os.replace(src, dst)
        except PermissionError:
            if wait is None:
                raise
            time.sleep(wait)


def _force_remove(func, path, exc_info):
    """rmtree helper: a copy of a read-only file is read-only too. Anything still in use is left behind."""
    try:
        os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
        func(path)
    except OSError:
        pass


class Checker:
    """name: shown in prompts. app_dir: the folder the app runs from.
    on_update(checker, update): called from the checker thread when there's something new.
    log(text): where to report (called from the checker thread)."""

    def __init__(self, name, app_dir, on_update, log=print):
        self.name = name
        self.app_dir = os.path.abspath(app_dir)
        self.on_update = on_update
        self.log = log
        self.ignored = None       # sha the user said "ignore" to (until the app restarts)
        self._known_current = None  # copy mode: remote sha already compared and found the same
        self._said = set()
        self.mode, self.repo = self._find_repo()
        self._net = None

    # ---------------------------------------------------------------- where the code comes from
    def _find_repo(self):
        try:
            return "git", git(self.app_dir, "rev-parse", "--show-toplevel")
        except UpdateError:
            pass
        src = os.path.join(self.app_dir, SOURCE_FILE)
        if os.path.exists(src):
            with open(src, encoding="utf-8-sig") as f:
                path = f.read().strip()
            if path:
                return "copy", path
        return None, None

    def _say_once(self, key, text):
        if key not in self._said:
            self._said.add(key)
            self.log(text)

    # ---------------------------------------------------------------- one check
    def check(self):
        """Returns an Update, "current", "offline" (GitHub not reachable) or "off" (can't check)."""
        if self.mode is None:
            self._say_once("off", "update check off: no git clone here and no %s" % SOURCE_FILE)
            return "off"
        if self.mode == "copy" and not os.path.isdir(self.repo):
            self._say_once("norepo", "update check off: %s names %s, which doesn't exist" % (SOURCE_FILE, self.repo))
            return "off"
        try:
            out = git(self.repo, "ls-remote", "origin", "refs/heads/" + BRANCH)
        except UpdateError as e:
            self._say_once("offline", "update check: GitHub not reachable (%s); will try again when the network changes" % e)
            return "offline"
        self._said.discard("offline")
        remote = out.split()[0] if out else None
        if not remote or remote == self.ignored:
            return "current"
        return self._check_git(remote) if self.mode == "git" else self._check_copy(remote)

    def _fetch(self, sha):
        try:
            git(self.repo, "cat-file", "-e", sha + "^{commit}")
        except UpdateError:
            git(self.repo, "fetch", "--quiet", "origin", BRANCH, timeout=FETCH_TIMEOUT)

    def _check_git(self, remote):
        branch = git(self.repo, "rev-parse", "--abbrev-ref", "HEAD")
        if branch != BRANCH:
            self._say_once("branch", "update check: on branch %s, not %s; not offering updates" % (branch, BRANCH))
            return "current"
        head = git(self.repo, "rev-parse", "HEAD")
        if head == remote:
            return "current"
        try:
            self._fetch(remote)
        except UpdateError as e:
            self.log("update check: download failed (%s)" % e)
            return "offline"
        try:
            git(self.repo, "merge-base", "--is-ancestor", "HEAD", remote)
        except UpdateError:
            self._say_once("ahead", "update check: this copy has commits that aren't on GitHub; not offering updates")
            return "current"
        subjects = git(self.repo, "log", "--format=- %s", "-n", "8", "HEAD.." + remote)
        files = git(self.repo, "diff", "--name-only", "HEAD", remote).splitlines()
        return Update(remote, subjects, files)

    def _manifest(self, sha):
        try:
            text = git(self.repo, "show", "%s:%s" % (sha, MANIFEST))
        except UpdateError:
            raise UpdateError("%s is missing from the repo" % MANIFEST)
        pats = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
        tree = git(self.repo, "ls-tree", "-r", "--name-only", sha).splitlines()
        return [p for p in tree if any(fnmatch.fnmatchcase(p, pat) for pat in pats)]

    def _check_copy(self, remote):
        if remote == self._known_current:
            return "current"
        try:
            self._fetch(remote)
            changed, local = self._compare(remote)
        except UpdateError as e:
            self.log("update check: %s" % e)
            return "offline"
        if local:
            # Not an old version of main: a test build from a branch, or edited here. Replacing it with
            # main would undo that work, so leave the whole install alone until it matches main again.
            self._say_once("local:" + remote, "update check: %s here isn't any version from GitHub's %s "
                           "(a test build?); not offering updates" % (", ".join(local), BRANCH))
            return "current"
        if not changed:
            self._known_current = remote
            return "current"
        changed = [path for path, _, _ in changed]
        try:
            subjects = git(self.repo, "log", "--format=- %s", "-n", "5", remote, "--", *changed)
        except UpdateError:
            subjects = ""
        return Update(remote, subjects, changed)

    def _compare(self, sha):
        """Compare the installed files with main at `sha`. Returns (changed, local).
        changed: (repo path, installed bytes or None, new bytes) for each file that's missing or an older version.
        local: names of files that are neither, such as a test build."""
        changed, local = [], []
        for path in self._manifest(sha):
            name = os.path.basename(path)
            new = git(self.repo, "show", "%s:%s" % (sha, path), binary=True)
            try:
                mine = _read(os.path.join(self.app_dir, name))
            except OSError as e:
                raise UpdateError("%s couldn't be read (%s). Close anything using it, then try again." % (name, e))
            if mine is not None and _same(mine, new):
                continue
            if mine is None or self._older_version(sha, path, mine):
                changed.append((path, mine, new))
            else:
                local.append(name)
        return changed, local

    def _older_version(self, sha, path, data):
        """True if `data` is the file as it was at some commit of main up to `sha`."""
        blobs = set()
        raw = git(self.repo, "log", "-m", "--format=", "--raw", "--no-abbrev", sha, "--", path)
        for ln in raw.splitlines():
            parts = ln.split()
            if ln.startswith(":") and len(parts) > 3:
                blobs.add(parts[3])
        for variant in {data, data.replace(b"\r\n", b"\n")}:
            if git(self.repo, "hash-object", "--stdin", input=variant) in blobs:
                return True
        return False

    # ---------------------------------------------------------------- applying an update
    def apply(self, update):
        """Install `update`, or raise UpdateError with a reason and what to do about it.
        The prompt may have been open for hours, so this looks at the install again first. It needs no network."""
        if self.mode is None or not os.path.isdir(self.repo):
            raise UpdateError("%s wasn't updated because its git folder can't be found. If it moved, put the new place in "
                              "%s, then try again." % (self.app_dir, SOURCE_FILE))
        if self.mode == "git":
            self._apply_git(update.sha)
        else:
            self._apply_copy(update.sha)

    def _require_main(self):
        branch = git(self.repo, "rev-parse", "--abbrev-ref", "HEAD")
        if branch != BRANCH:
            where = "not on any branch" if branch == "HEAD" else "on branch %s" % branch
            raise UpdateError("%s is %s, so it wasn't updated. Switch back to %s, then try again."
                              % (self.repo, where, BRANCH))

    def _apply_git(self, sha):
        self._require_main()
        try:
            git(self.repo, "merge-base", "--is-ancestor", "HEAD", sha)
        except UpdateError:
            raise UpdateError("%s has commits that aren't in this update, so it wasn't updated. Get them onto "
                              "GitHub's %s, or check for updates again." % (self.repo, BRANCH))
        dirty = git(self.repo, "status", "--porcelain", "--untracked-files=no")
        if dirty:
            raise UpdateError("files in %s were edited here, so it wasn't updated. Undo the edits or get them onto "
                              "GitHub's %s, then try again:\n%s" % (self.repo, BRANCH, dirty[:400]))
        # A file in use is what makes git stop halfway on Windows, so look for one before starting.
        for path in git(self.repo, "diff", "--name-only", "--no-renames", "-z", "HEAD", sha).split("\0"):
            self._require_free(os.path.join(self.repo, path))
        self._require_main()  # again, so a branch switch has almost no time to slip in
        try:
            # --no-overwrite-ignore: git would otherwise replace the user's ignored files without asking
            git(self.repo, "merge", "--ff-only", "--no-overwrite-ignore", "--quiet", sha, timeout=FETCH_TIMEOUT)
        except UpdateError as e:
            if git(self.repo, "rev-parse", "HEAD") != sha:  # else it did install, and only a git hook failed
                # Never clean up here: only the user can tell their own files from half an update.
                if git(self.repo, "status", "--porcelain", "--untracked-files=no"):
                    raise UpdateError("the update stopped partway in %s, and nothing was cleaned up in case some of the "
                                      "files are yours. Run \"git status\" there to see them. If none are, \"git reset "
                                      "--hard\" puts the old version back; then try again.\n%s" % (self.repo, e))
                raise UpdateError("%s wasn't updated. If git names files below, move them out of the way, then try "
                                  "again.\n%s" % (self.repo, e))
        self.log("updated to %s" % sha[:7])

    def _require_free(self, path):
        """Raise if another program has the file open in a way that stops it being replaced."""
        try:
            if os.path.isfile(path):
                _replace(path, path)  # onto itself: changes nothing, but fails if the file is in use
        except OSError:
            raise UpdateError("%s is in use, so nothing was updated. Close the program using it, then try again." % path)

    def _apply_copy(self, sha):
        changed, local = self._compare(sha)
        if local:
            raise UpdateError("%s in %s can't be replaced by this update: a test build, an edited file or something newer. "
                              "Nothing was changed. To update, first put back a version from GitHub's %s."
                              % (", ".join(local), self.app_dir, BRANCH))
        backup = os.path.join(self.app_dir, "backup-previous")
        new_backup = not os.path.exists(backup)
        # Staged inside the install folder, and made with mkdir, so new files get that folder's permissions.
        staging = os.path.join(self.app_dir, ".update-" + uuid.uuid4().hex)
        done = []  # (name, its old copy or None, the bytes written)
        name = os.path.basename(backup)
        try:
            os.makedirs(backup, exist_ok=True)
            os.mkdir(staging)
            for path, mine, new in changed:  # write everything first, so running out of space changes nothing
                name = os.path.basename(path)
                with open(os.path.join(staging, name + ".new"), "wb") as f:
                    f.write(new)
                if mine is not None:
                    shutil.copy2(os.path.join(self.app_dir, name), os.path.join(staging, name + ".old"))
            for path, mine, new in changed:
                name = os.path.basename(path)
                dest = os.path.join(self.app_dir, name)
                _replace(os.path.join(staging, name + ".new"), dest, expected=[mine])
                done.append((name, None if mine is None else os.path.join(staging, name + ".old"), new))
            for kept, old, _ in done:
                self._keep(old, os.path.join(backup, kept))
        except Exception as e:
            stuck = []
            for finished, old, new in reversed(done):
                dest = os.path.join(self.app_dir, finished)
                try:
                    if old:
                        _replace(old, dest, expected=[new])
                    elif _read(dest) == new:
                        os.remove(dest)
                    else:
                        raise OSError("it was changed during the update")
                except OSError:  # in use, or just edited: leave it. The next try skips or refuses it.
                    stuck.append(finished)
                    self._keep(old, os.path.join(backup, finished))
            if new_backup and not stuck:
                try:
                    os.rmdir(backup)
                except OSError:
                    pass
            message = "%s couldn't be updated (%s). " % (name, e)
            if stuck:
                message += ("%s couldn't be put back, so the app has a mix of versions until the update finishes. "
                            % ", ".join(stuck))
            raise UpdateError(message + "Close anything using the app's files, check they aren't read-only, then try again.")
        finally:
            shutil.rmtree(staging, onerror=_force_remove)
        self.log("updated %s to %s (previous files in %s)"
                 % (", ".join(kept for kept, _, _ in done) or "nothing", sha[:7], backup))

    def _keep(self, old, place):
        """Move a replaced file to backup-previous. Every replaced file is a version that's on GitHub, so if this
        fails nothing is lost and the update still counts."""
        if not old:
            return
        try:
            if os.path.exists(place):
                os.chmod(place, stat.S_IWRITE | stat.S_IREAD)
            _replace(old, place)
        except OSError as e:
            self.log("couldn't keep the previous %s (%s)" % (os.path.basename(place), e))

    # ---------------------------------------------------------------- background loop
    def start(self):
        t = threading.Thread(target=self._loop, name="update-check", daemon=True)
        t.start()
        return t

    def _loop(self):
        time.sleep(FIRST_DELAY)
        while True:
            if self._net:
                self._net.clear()
            try:
                res = self.check()
            except Exception as e:  # never let the checker take the app down
                self.log("update check failed: %r" % e)
                res = "offline"
            if res == "off":
                return
            if isinstance(res, Update):
                try:
                    self.on_update(self, res)
                except Exception as e:
                    self.log("update prompt failed: %r" % e)
                time.sleep(RECHECK)
            elif res == "offline":
                if self._net is None:
                    self._net = _NetworkWatch()
                self._net.wait(OFFLINE_FALLBACK)
                time.sleep(SETTLE)
            else:
                time.sleep(RECHECK)


class _NetworkWatch:
    """Windows: an event set whenever an IP address is added or removed (network connect/disconnect).
    The watcher thread sits in NotifyAddrChange, which blocks in the OS and uses no CPU."""

    def __init__(self):
        self._event = threading.Event()
        if WINDOWS:
            threading.Thread(target=self._watch, name="network-watch", daemon=True).start()

    def _watch(self):
        import ctypes
        try:
            notify = ctypes.windll.iphlpapi.NotifyAddrChange
        except (AttributeError, OSError):
            return
        while True:
            if notify(None, None) != 0:  # NO_ERROR
                return  # fall back to the timer
            self._event.set()

    def clear(self):
        self._event.clear()

    def wait(self, timeout):
        self._event.wait(timeout)


# ---------------------------------------------------------------- helpers for the apps
def windows_prompt(name, update, extra=""):
    """Yes/No message box (works from any thread, no GUI toolkit needed). True = update."""
    import ctypes
    lines = update.summary.splitlines()[:6]
    text = ("A new version of %s is on GitHub.\n\n%s\n\n%s"
            "Update now? (recommended)\n\nYes: update and restart %s.\n"
            "No: ignore for now (not recommended). You'll be asked again next time %s starts."
            % (name, "\n".join(lines) or "(changes)", extra + "\n\n" if extra else "", name, name))
    MB_YESNO, MB_ICONINFORMATION, MB_TOPMOST, MB_SETFOREGROUND = 0x4, 0x40, 0x40000, 0x10000
    r = ctypes.windll.user32.MessageBoxW(None, text, name + " update",
                                         MB_YESNO | MB_ICONINFORMATION | MB_TOPMOST | MB_SETFOREGROUND)
    return r == 6  # IDYES


def windows_message(name, text, error=False):
    import ctypes
    ctypes.windll.user32.MessageBoxW(None, text, name, (0x10 if error else 0x40) | 0x40000)


def restart_later(argv, cwd, delay=3):
    """Start `argv` again after `delay` seconds from a separate process, so this one can exit first
    and free its ports. The caller exits right after."""
    code = ("import subprocess,time;time.sleep(%d);subprocess.Popen(%r,cwd=%r,creationflags=%d)"
            % (delay, list(argv), cwd, 0x00000008 | 0x00000200 if WINDOWS else 0))
    exe = sys.executable
    if WINDOWS:
        pyw = os.path.join(os.path.dirname(exe), "pythonw.exe")
        exe = pyw if os.path.exists(pyw) else exe
    subprocess.Popen([exe, "-c", code], cwd=cwd, stdin=subprocess.DEVNULL,
                     creationflags=(0x00000008 | 0x00000200) if WINDOWS else 0,
                     start_new_session=not WINDOWS)


if __name__ == "__main__":  # python updatecheck.py [app_dir]: one check, printed
    c = Checker("app", sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__)),
                on_update=None)
    print("mode:", c.mode, "repo:", c.repo)
    r = c.check()
    print(r if not isinstance(r, Update) else "%r\n%s\nfiles: %s" % (r, r.summary, r.files))
