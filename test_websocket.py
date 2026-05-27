import asyncio
import websockets
import json

async def test():
    uri = "ws://localhost:8000/predict-stream"
    
    try:
        async with websockets.connect(uri) as websocket:
            print("✓ Connected to WebSocket!")
            
            # Send partial data
            print("\nSending: age=45")
            await websocket.send(json.dumps({"age": 45}))
            
            # Receive prediction
            response = await websocket.recv()
            print("Response:")
            print(json.dumps(json.loads(response), indent=2))
            
    except Exception as e:
        print(f"✗ Error: {e}")

asyncio.run(test())