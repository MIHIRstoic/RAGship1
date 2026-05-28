import { createClient } from '@supabase/supabase-js';
import OpenAI from 'openai';
import { NextResponse } from 'next/server';

const supabase = createClient(
  process.env.NEXT_PUBLIC_SUPABASE_URL!, 
  process.env.NEXT_PUBLIC_SUPABASE_PUBLISHABLE_DEFAULT_KEY!
);

// 1. Initialize Groq client for Text Generation (Chat)
const groq = new OpenAI({
  apiKey: process.env.GROQ_API_KEY, 
  baseURL: "https://api.groq.com/openai/v1"
});

// 2. Initialize a Free Embedding client using HuggingFace's serverless pipeline
const freeEmbeddings = new OpenAI({
  apiKey: "hf_vbe... (Not needed for this public community endpoint)",
  baseURL: "https://api-inference.huggingface.co/v1"
});

export async function POST(req: Request) {
  try {
    const { query } = await req.json();
    
    // 3. Generate a 100% Free Vector Embedding using an open-source model
    const emb = await freeEmbeddings.embeddings.create({ 
      model: 'BAAI/bge-small-en-v1.5', 
      input: query 
    });
    
    // Validate that we received a real array before querying database
    if (!emb.data?.[0]?.embedding) {
      throw new Error("Failed to generate free vector embeddings.");
    }

    // 4. Query your Supabase Vector database
    const { data: results, error } = await supabase.rpc('match_documents', {
      query_embedding: emb.data[0].embedding, // Passed directly as an array
      match_threshold: 0.0,
      match_count: 5,
    });
    
    if (error) return NextResponse.json({ error: error.message }, { status: 500 });
    
    const context = results?.map((r: any) => r.content).join('\n---\n') || '';
    
    // 5. Run the chat response through Groq
    const completion = await groq.chat.completions.create({
      model: 'llama-3.3-70b', 
      messages: [
        { 
          role: 'system', 
          content: 'You are a helpful assistant. Use the provided context to answer. If the answer is not in the context, say you do not know.' 
        },
        { role: 'user', content: `Context: ${context}\n\nQuestion: ${query}` }
      ],
    });
    
    return NextResponse.json({ 
      answer: completion.choices[0].message.content, 
      sources: results 
    });
    
  } catch (error: any) {
    console.error("API Route Error:", error);
    return NextResponse.json({ error: error.message }, { status: 500 });
  }
}