# Museum Chat API

This is a FastAPI-based chat API that provides streaming responses from an OpenAI-compatible LLM API.



## Setup

1. Clone the repository
2. Create a `.env` file with the following variables:
   ```
   LLM_API_URL=your_llm_api_url
   LLM_API_KEY=your_api_key
   MODEL_NAME=your_full_llm_name
   API_KEY=your_secret_key_here
   ```
3. Build and run the container:

```bash
docker compose up -d

# Check status
docker ps

# View logs
docker logs chat-api
```
## System

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Client App    │    │   FastAPI       │    │   LLM API       │
│                 │    │   Chat System   │    │   (External)    │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         │ HTTP POST             │ HTTP POST             │
         │ /chat/stream          │ /v1/chat/completions  │
         │                       │                       │
         ▼                       ▼                       ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Request Flow                                 │
│                                                                 │
│ 1. Client Request                                               │
│    ├── messages: [user conversation]                            │
│    ├── audience_profile: "children|students|adults|experts"     │
│    └── stream: true                                             │
│                                                                 │
│ 2. Profile-Based Few-Shot Loading                               │
│    ├── Load few_shot_{profile}.json                             │
│    ├── Combine with user messages                               │
│    └── Add system prompts & examples                            │
│                                                                 │
│ 3. LLM API Call                                                 │
│    ├── Forward enhanced request                                 │
│    ├── Receive streaming response                               │
│    └── Real-time relay to client                                │
│                                                                 │
│ 4. Tagged Response                                              │
│    └── <tag>{"category": "X", "tag": "Y"}</tag> Content         │
└─────────────────────────────────────────────────────────────────┘
```





## API Usage

### Endpoint
```
POST http://your-server:8000/chat/stream
```

### Headers
```
Content-Type: application/json
Accept: text/event-stream
Authorization: your-api-key
```

### Request Body
```json
{
  "messages": [
    {"role": "user", "content": "Wie funktioniert der Roboter?"}
  ],
  "stream": true,
  "audience_profile": "children"
}
```

### Example cURL Request
```bash
curl -N -X POST "http://your-server:8000/chat/stream" \
  -H "Content-Type: application/json" \
  -H "Accept: text/event-stream" \
  -H "Authorization: your_secret_key_here" \
  -d '{
    "messages": [
      {"role": "user", "content": "Wie erkennt der Roboter was um sich herum ist?"}
    ],
    "stream": true,
    "audience_profile": "children"
  }'
```

## Few-Shot Learning System

### Structure
Each audience profile has a dedicated few-shot file containing:

1. **System Message**: Defines AI behavior and language style
2. **Example Questions**: German questions typical for museum visitors
3. **Example Responses**: Demonstrates proper tagging and tone

### Example: Children Profile (`few_shot_children.json`)
```json
[
  {
    "role": "system",
    "content": "You are a friendly museum guide robot! Use simple and fun language for children..."
  },
  {
    "role": "user", 
    "content": "Wie weiß der Roboter, was um ihn herum ist?"
  },
  {
    "role": "assistant",
    "content": "<tag>{\"category\": \"Roboter\", \"tag\": \"Sensoren\"}</tag> Wow! The robot is like having super amazing eyes and ears!..."
  }
]
```

### Tag System
All responses include contextual tags for content categorization:

**Available Tags:**
- `[Synchrotron][Modul]` - Accelerator components
- `[Synchrotron][Kanal]` - Particle beam pathway  
- `[Synchrotron][Magnet]` - Magnetic systems
- `[Roboter][Sensoren]` - Robot sensors
- `[Roboter][Display]` - Robot interface
- `[Roboter][Gesicht]` - Robot appearance

## Expected Response Examples

### Children Profile Response
```
<tag>{"category": "Roboter", "tag": "Sensoren"}</tag> Wow! The robot is like having super amazing eyes and ears! It has many sensors, just like you have eyes to see and ears to hear. These sensors help the robot "see" things around it, knowing where walls are and where people are, so it won't bump into things!
```

### Experts Profile Response  
```
<tag>{"category": "Roboter", "tag": "Sensoren"}</tag> The robot employs multi-sensor fusion SLAM (Simultaneous Localization and Mapping) technology. Primary sensors include: 2D/3D LiDAR for environmental scanning and obstacle detection, RGB-D cameras providing visual odometry, IMU (Inertial Measurement Unit) supplying attitude and acceleration data...
```
Test