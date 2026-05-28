import { createClient } from '@supabase/supabase-js';
import OpenAI from 'openai';
import { NextResponse } from 'next/server';

const supabase = createClient(
  process.env.NEXT_PUBLIC_SUPABASE_URL!, 
  process.env.NEXT_PUBLIC_SUPABASE_PUBLISHABLE_DEFAULT_KEY!
);

// Initialize Groq client for Text Generation (Chat)
const groq = new OpenAI({
  apiKey: process.env.GROQ_API_KEY, 
  baseURL: "https://api.groq.com/openai/v1"
});

export async function POST(req: Request) {
  try {
    const { query } = await req.json();
    
    if (!query) {
      return NextResponse.json({ error: "Query text is required." }, { status: 400 });
    }

    // 1. Invoke your Supabase RPC function.
    // Note: If your 'match_documents' function expects a raw text query to generate 
    // embeddings inside the database, pass it directly. If it requires a vector array,
    // we use a reliable, free community backup endpoint below:
    
    let embeddingArray: number[];
    
    try {
      const embedResponse = await fetch(
        "https://api-inference.huggingface.co/pipeline/feature-extraction/sentence-transformers/all-MiniLM-L6-v2",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ inputs: query })
        }
      );
      
      const resData = await embedResponse.json();
      
      if (Array.isArray(resData)) {
        embeddingArray = resData;
      } else {
        throw new Error("Invalid embedding structure returned from server.");
      }
    } catch (embedError) {
      console.error("Embedding generation failed:", embedError);
      return NextResponse.json({ 
        error: "Failed to generate a valid vector embedding for the query. Please try again." 
      }, { status: 500 });
    }

    // 2. Query your Supabase Vector database with a guaranteed clean array
    const { data: results, error } = await supabase.rpc('match_documents', {
      query_embedding: embeddingArray, 
      match_threshold: 0.0,
      match_count: 5,
    });
    
    if (error) return NextResponse.json({ error: error.message }, { status: 500 });
    
    const context = results?.map((r: any) => r.content).join('\n---\n') || '';
    
    // 3. Run the chat response through Groq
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