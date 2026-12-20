"""Isolated two-request client fixture only. Preserve cache and scheduler."""
from pathlib import Path
from hashlib import sha256
s=Path("async.orig").read_text()
assert sha256(s.encode()).hexdigest()=="f2008c5f57646c6e3254f8f3e9a4c680533715ea0a3ec0afddaf5cbb57a7ae4e"
anchor="        await self.engine_core.add_request_async(request)\n\n        if self.log_requests:"
assert s.count(anchor)==1
s=s.replace(anchor,'''        from pathlib import Path as MarkerPath
        marker = MarkerPath("/ie027-trace/active")
        if marker.exists() and marker.read_text().startswith("pair"):
            group = marker.read_text()
            if not hasattr(self, "_fixture_lock"):
                self._fixture_lock = asyncio.Lock()
            async with self._fixture_lock:
                leader = getattr(self, "_fixture_group", None) is None
                if leader:
                    self._fixture_group = group
                    self._fixture_ready = asyncio.Event()
                else:
                    assert self._fixture_group == group
                    await self.engine_core.add_request_async(request)
                    self._fixture_ready.set()
            if leader:
                try:
                    await self.pause_generation(mode="keep", clear_cache=False)
                    await self.engine_core.add_request_async(request)
                    await asyncio.wait_for(self._fixture_ready.wait(), timeout=5)
                finally:
                    self._fixture_group = None
                    await self.resume_generation()
        else:
            await self.engine_core.add_request_async(request)

        if self.log_requests:''')
s=s.replace("self._fixture_ready = asyncio.Event()", """self._fixture_ready = asyncio.Event()
                    self._fixture_paused = asyncio.Event()""").replace("assert self._fixture_group == group", """assert self._fixture_group == group
                    await asyncio.wait_for(self._fixture_paused.wait(), timeout=5)""").replace("await asyncio.wait_for(self._fixture_ready.wait()", """self._fixture_paused.set()
                    await asyncio.wait_for(self._fixture_ready.wait()""")
compile(s,"async_llm.py","exec")
Path("async_llm.py").write_text(s)
