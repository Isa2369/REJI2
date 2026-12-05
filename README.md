# FlatMood own LaMa backend

Independent experimental CPU inpainting backend. Does not modify the main FlatMood website.

Deploy to Railway as a Dockerfile service, then generate a public domain. Railway's PORT is honored. First startup downloads model weights and may take time.

Routes: GET /health, POST /inpaint with JSON {"image":"<base64>","mask":"<base64>"}. White mask pixels are removed. Optional LAMA_BACKEND_TOKEN protects both endpoints via Authorization: Bearer <token>.

Set LAMA_BACKEND_URL on the separate FlatMood Vercel test project to the Railway HTTPS origin, and the matching LAMA_BACKEND_TOKEN if used. No secrets belong in this repository.

This code is an experimental baseline and has not yet passed a live inference test. Railway usage may consume trial credits.
