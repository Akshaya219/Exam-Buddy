import asyncio
import ollama

async def main():
    client = ollama.AsyncClient(host='http://localhost:11434')
    res = await client.list()
    names = [getattr(m, 'model', getattr(m, 'name', '')) for m in getattr(res, 'models', [])]
    print('MODELS INSTALLED:', names)
    print('Testing chat with qwen2.5:7b...')
    chat_res = await client.chat(model='qwen2.5:7b', messages=[{'role': 'user', 'content': 'hi'}])
    print('RESPONSE:', chat_res.get('message', {}).get('content', ''))

if __name__ == '__main__':
    asyncio.run(main())
