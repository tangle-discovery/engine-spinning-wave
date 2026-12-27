"""At most two heavy jobs at once on this box, first come first served: with slot(): ...   SLOT_PRIO=0 in the environment goes to the front."""
import fcntl, time, os, contextlib
@contextlib.contextmanager
def slot(n=2, name="heavy"):
    os.makedirs("/tmp/slots/queue", exist_ok=True); fs = [open(f"/tmp/slots/{name}{i}", "w") for i in range(n)]; got = None
    me = f"/tmp/slots/queue/{os.environ.get('SLOT_PRIO','5')}-{time.time():.3f}-{os.getpid()}"; open(me, "w").close()
    try:
        while got is None:
            line = []
            for q in sorted(os.listdir("/tmp/slots/queue")):
                try: os.kill(int(q.rsplit("-", 1)[1]), 0); line.append(q)
                except ProcessLookupError:
                    try: os.remove(f"/tmp/slots/queue/{q}")
                    except FileNotFoundError: pass
            if os.path.basename(me) in line[:1]:
                for f in fs:
                    try: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB); got = f; break
                    except BlockingIOError: pass
            if got is None: time.sleep(0.3)
    finally:
        try: os.remove(me)
        except FileNotFoundError: pass
    try: yield
    finally: fcntl.flock(got, fcntl.LOCK_UN); [f.close() for f in fs]
