#!/usr/bin/env python3
"""
Test Integrated Museum Chat System with RAG
测试集成后的博物馆聊天系统
"""

import asyncio
import httpx
import json
import sys

# Test configuration
API_BASE_URL = "http://localhost:8000"

# Test questions for different user profiles
TEST_QUESTIONS = {
    "children": [
        "机器人是怎么看东西的？",
        "那个大圆机器是干什么的？"
    ],
    "adults": [
        "机器人如何实现自主导航？",
        "同步加速器的工作原理是什么？"
    ],
    "experts": [
        "机器人的多传感器融合SLAM算法实现细节？",
        "同步加速器的磁场均匀性和束流动力学参数？"
    ]
}

async def test_chat_endpoint(question: str, audience_profile: str = "adults", use_rag: bool = True):
    """Test the integrated chat endpoint"""
    
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "Authorization": "your_secret_key_here"  # Replace with actual API key
    }
    
    payload = {
        "messages": [
            {"role": "user", "content": question}
        ],
        "stream": True,
        "audience_profile": audience_profile,
        "use_rag": use_rag
    }
    
    print(f"\n🔍 Testing: '{question}' (Profile: {audience_profile}, RAG: {use_rag})")
    print("=" * 60)
    
    try:
        async with httpx.AsyncClient() as client:
            async with client.stream(
                "POST",
                f"{API_BASE_URL}/chat/stream",
                headers=headers,
                json=payload,
                timeout=30.0
            ) as response:
                
                if response.status_code != 200:
                    print(f"❌ Error: HTTP {response.status_code}")
                    error_text = await response.aread()
                    print(f"Error details: {error_text.decode()}")
                    return False
                
                print("📡 Streaming response:")
                response_content = ""
                
                async for line in response.aiter_lines():
                    if line.startswith("data: "):
                        data = line[6:]  # Remove "data: " prefix
                        
                        if data.strip() == "[DONE]":
                            break
                        
                        try:
                            chunk_data = json.loads(data)
                            
                            if "choices" in chunk_data and len(chunk_data["choices"]) > 0:
                                choice = chunk_data["choices"][0]
                                if "delta" in choice and "content" in choice["delta"]:
                                    content = choice["delta"]["content"]
                                    print(content, end="", flush=True)
                                    response_content += content
                            elif "error" in chunk_data:
                                print(f"\n❌ Error: {chunk_data['error']}")
                                return False
                                
                        except json.JSONDecodeError:
                            continue
                
                print(f"\n\n✅ Response received ({len(response_content)} characters)")
                return True
                
    except Exception as e:
        print(f"❌ Exception: {e}")
        return False

async def test_health_endpoints():
    """Test health and RAG status endpoints"""
    
    print("\n🏥 Testing Health Endpoints")
    print("=" * 40)
    
    # Test health endpoint
    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(f"{API_BASE_URL}/health", timeout=10.0)
            
            if response.status_code == 200:
                health = response.json()
                print(f"✅ Health Status: {health.get('status', 'unknown')}")
                print(f"📊 RAG System: {health.get('rag_system', 'unknown')}")
                print(f"🔢 Version: {health.get('version', 'unknown')}")
            else:
                print(f"❌ Health check failed: HTTP {response.status_code}")
                return False
                
    except Exception as e:
        print(f"❌ Health check exception: {e}")
        return False
    
    # Test RAG status endpoint
    try:
        headers = {"Authorization": "your_secret_key_here"}
        async with httpx.AsyncClient() as client:
            response = await client.get(
                f"{API_BASE_URL}/rag/status",
                headers=headers,
                timeout=10.0
            )
            
            if response.status_code == 200:
                rag_status = response.json()
                print(f"\n🧠 RAG Status:")
                print(f"   - RAG Enabled: {rag_status.get('rag_enabled', False)}")
                print(f"   - Embedding Model: {rag_status.get('embedding_model_ready', False)}")
                print(f"   - Cross Encoder: {rag_status.get('cross_encoder_ready', False)}")
                print(f"   - Vector Store: {rag_status.get('vector_store_ready', False)}")
            else:
                print(f"❌ RAG status check failed: HTTP {response.status_code}")
                return False
                
    except Exception as e:
        print(f"❌ RAG status check exception: {e}")
        return False
    
    return True

async def run_comprehensive_test():
    """Run comprehensive test of the integrated system"""
    
    print("🧪 Testing Integrated Museum Chat System with RAG")
    print("=" * 60)
    
    # Test health endpoints
    health_ok = await test_health_endpoints()
    if not health_ok:
        print("❌ Health check failed. Please check if the API is running.")
        return False
    
    # Test chat functionality for different profiles
    print("\n💬 Testing Chat Functionality")
    print("=" * 40)
    
    all_tests_passed = True
    
    for profile, questions in TEST_QUESTIONS.items():
        print(f"\n👥 Testing {profile.upper()} profile:")
        
        for question in questions:
            success = await test_chat_endpoint(question, profile, use_rag=True)
            if not success:
                all_tests_passed = False
            
            # Small delay between tests
            await asyncio.sleep(1)
    
    # Test RAG vs Non-RAG comparison
    print("\n🔄 Comparing RAG vs Non-RAG Responses")
    print("=" * 45)
    
    test_question = "机器人如何导航？"
    
    print("\n📝 Testing WITHOUT RAG:")
    await test_chat_endpoint(test_question, "adults", use_rag=False)
    
    print("\n📚 Testing WITH RAG:")
    await test_chat_endpoint(test_question, "adults", use_rag=True)
    
    # Summary
    print("\n" + "=" * 60)
    if all_tests_passed:
        print("✅ All tests completed successfully!")
        print("🎉 Integrated RAG system is working properly!")
    else:
        print("❌ Some tests failed. Please check the logs above.")
    
    return all_tests_passed

def main():
    """Main function"""
    print("Museum Chat API with RAG - Integrated System Test")
    print("Make sure the API is running on port 8000")
    print("Update API_KEY in this script if needed")
    
    try:
        result = asyncio.run(run_comprehensive_test())
        sys.exit(0 if result else 1)
    except KeyboardInterrupt:
        print("\n⏹️  Test interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n💥 Unexpected error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
