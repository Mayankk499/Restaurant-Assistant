import express from "express";
import path from 'path';
import { config } from "dotenv";

import { ChatGoogleGenerativeAI } from "@langchain/google-genai";
import { AgentExecutor, createToolCallingAgent } from "langchain/agents";
import { DynamicStructuredTool } from "langchain/tools";
import { ChatPromptTemplate } from "@langchain/core/prompts";
import { z } from "zod";
import { tr } from "zod/v4/locales";

config();

const __dirname = path.resolve();

const model = new ChatGoogleGenerativeAI({
  model: "models/gemini-2.5-flash",
  maxOutputTokens: 2048,
  temperature: 0.7,
  apiKey: process.env.GOOGLE_API_KEY,
});

const getMenuTool = new DynamicStructuredTool({
  name: "getMenuTool",
  description:
    "Returns the final answer for today's menu for the given category (breakfast, lunch, or dinner). Use this tool to directly the user's menu question.",
  schema: z.object({
    category: z
      .string()
      .describe("Type of food. Example: breakfast, lunch, dinner"),
  }),
  func: async ({ category }) => {
    const menus = {
      breakfast:
        "bread, eggs, fruits, Samosa, poha, Aloo paratha, sandwitch, Masala Chai",
      lunch:
        "sandwiches, rice & curry, dal-chawal, pasta, salads, chapati-sabzi, fried rice, salad bowl, thali, lassi",
      dinner: "roti-sabzi, biryani, pizza, grilled chicken, soups",
    };
    return menus[category.toLowerCase()] || "No menu found for that category.";
  },
});

const prompt = ChatPromptTemplate.fromMessages([
    ["system", "You are a helpful assistent that uses tools when needed."],
    ["human", "{input}"],
    ["ai", "{agent_scratchpad}"]
]);

const agent = await createToolCallingAgent({
    llm: model,
    tools: [getMenuTool],
    prompt
});

const executor = await AgentExecutor.fromAgentAndTools({
    agent,
    tools:[getMenuTool],
    // verbose: true,
    maxIterations: 1,
    returnIntermediateSteps: true
})

const app = express();
app.use(express.json());

const PORT = process.env.PORT;

app.get("/", (req, res) => {
   res.sendFile(path.join(__dirname, 'public', 'index.html'));
});

app.post('/api/chat', async(req, res) => {
    const userInput = req.body.input;
    console.log(("userInput : ", userInput));

    try {
        const response = await executor.invoke({input: userInput});
        console.log("Agent full response", response);
        const data = response.intermediateSteps[0].observation;

        if(response.output && response.output != 'Agent stopped due to max iterations.'){
            return res.json({output: response.output});
        }else if(data != null){
            return res.json({output: data});
        }
        res.status(500).json({output: "Agent couldn't find a valid answer."});
        
    } catch (error) {
        console.log("Error during executions :( ", error);
        res.status(500).json({output: "Sorry, something went wrong. Please try again."});
        
    }
    
});

app.listen(PORT, () => {
  console.log(`Server is listening on ${PORT}`);
});
