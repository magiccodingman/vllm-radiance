"""Synthetic checks against a private loopback backend. No user content."""

import asyncio
import base64
import io
import json
import os
import sys
import time
from pathlib import Path

import httpx
from PIL import Image, ImageDraw, ImageFont

clock = time.monotonic


def picture(code, color):
    image = Image.new("RGB", (1664, 1152), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype("DejaVuSans.ttf", 44)
    draw.rectangle((120, 80, 1550, 280), fill=color)
    draw.text((132, 360), f"Shipment reference   {code}", font=font, fill="black")
    draw.text((132, 470), "Destination   Virginia", font=font, fill="black")
    f = io.BytesIO()
    image.save(f, format="PNG")
    return "data:image/png;base64," + base64.b64encode(f.getvalue()).decode()


def vram():
    return [
        int(Path(f"/sys/class/drm/renderD{i}/device/mem_info_vram_used").read_text())
        for i in (128, 129)
    ]


async def main():
    headers = {"Authorization": "Bearer " + os.environ["RAD_TRIAL_KEY"]}
    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:19883", headers=headers, timeout=210, trust_env=False
    ) as h:

        async def post(label, data, model="muse15", route="chat/completions"):
            start = clock()
            r = await h.post(
                "/v1/" + route,
                json={
                    "model": model,
                    "temperature": 0,
                    "max_tokens": 512,
                    "reasoning_effort": "low",
                    **data,
                },
            )
            if not r.is_success:
                print(
                    json.dumps(
                        {
                            "label": label,
                            "status": r.status_code,
                            "detail": r.text[:200],
                        }
                    )
                )
                r.raise_for_status()
            c = r.json()["choices"][0]
            m = c.get("message", {})
            value = m.get("content") or c.get("text", "")
            print(
                json.dumps(
                    {
                        "label": label,
                        "model": model,
                        "seconds": clock() - start,
                        "text": value[:160],
                        "usage": r.json().get("usage"),
                        "vram": vram(),
                        "finish": c.get("finish_reason"),
                        "tools": m.get("tool_calls"),
                        "scores": c.get("logprobs"),
                    }
                ),
                flush=True,
            )
            return c

        def chat(text):
            return {"messages": [{"role": "user", "content": text}]}

        async def image(model, label, code, color):
            content = [
                {"type": "image_url", "image_url": {"url": picture(code, color)}},
                {
                    "type": "text",
                    "text": "Read the shipment reference and banner color. Only those two.",
                },
            ]
            return await post(
                label, {"messages": [{"role": "user", "content": content}]}, model
            )

        print(json.dumps({"label": "loaded", "vram": vram()}))
        await post("plain", chat("Say hello."))
        await image("muse15", "cold", "NX7392", "red")
        await image("muse15", "warm-new", "VB8271", "blue")
        await asyncio.gather(
            image("muse15", "mixed", "GR3554", "green"),
            post("peer", chat("Name two fruits.")),
        )

        if sys.argv[1:] == ["fleet"]:
            await image("trial535", "switch", "AZ9012", "blue")
            await asyncio.gather(
                post("alt", chat("Name two birds."), "trial535"),
                post("base", chat("Name two trees.")),
            )
            await image("muse15", "restore", "ZZ1255", "red")


if __name__ == "__main__":
    asyncio.run(main())
