import { createClient } from '@supabase/supabase-js';
import OpenAI from 'openai';
import { NextResponse } from 'next/server';

const supabase = createClient(
  process.env.NEXT_PUBLIC_SUPABASE_URL!, 
  process.env.NEXT_PUBLIC_SUPABASE_PUBLISHABLE_DEFAULT_KEY!
);

// 1. Initialize the Groq SDK client using the OpenAI compatibility layer
const groq = new OpenAI({
  apiKey: process.env.GROQ_API_KEY, 
  baseURL: "https://api.groq.com/openai/v1"
});

// NOTE: If you don't have a $5 OpenAI balance, you can switch this client 
// to a free huggingface transformer or use Supabase's local embedding generation.
const openaiEmbeddings = new OpenAI({
  apiKey: process.env.OPENAI_API_KEY // Requires active billing balance if using OpenAI
});

export async function POST(req: Request) {
  try {
    const { query } = await req.json();
    
    // Generate text embeddings
    const emb = await openaiEmbeddings.embeddings.create({ 
      model: 'text-embedding-3-small', 
      input: query 
    });
    
    // Query Supabase vector database
    const { data: results, error } = await supabase.rpc('match_documents', {
      query_embedding: JSON.stringify(emb.data[0].embedding),
      match_threshold: 0.0,
      match_count: 5,
    });
    
    if (error) return NextResponse.json({ error: error.message }, { status: 500 });
    
    const context = results?.map((r: any) => r.content).join('\n---\n') || '';
    
    // 2. Call Groq instead of OpenAI for the RAG response answer generation
    const completion = await groq.chat.completions.create({
      model: 'llama-3.3-70b', // Uses Groq's high performance open-weights model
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
    return NextResponse.json({ error: error.message }, { status: 500 });
  }
}