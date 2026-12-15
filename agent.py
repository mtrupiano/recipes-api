"""
Please provide the full URL to your recipes-api GitHub repository below.
"""
from github import Github, Auth, UnknownObjectException
from llama_index.core.agent import ReActAgent, FunctionAgent, AgentWorkflow
from llama_index.core.tools import FunctionTool, BaseTool
from llama_index.llms.openai import OpenAI
from llama_index.core.workflow import Context
import asyncio
from llama_index.core.agent.workflow import AgentOutput, ToolCall, ToolCallResult
from llama_index.core.prompts import RichPromptTemplate
import dotenv
import os

repo_url = "https://github.com/mtrupiano/recipes-api.git"

dotenv.load_dotenv()

llm = OpenAI(
    model=os.getenv("OPENAI_MODEL") or "",
    api_key=os.getenv("OPENAI_API_KEY"),
    api_base=os.getenv("OPENAI_BASE_URL"),
)

token = os.getenv("GITHUB_TOKEN")
git = Github(auth=Auth.Token(token.strip().strip("'\""))) if token else Github()

repo_name = repo_url.split('/')[-1].replace('.git', '')
username = repo_url.split('/')[-2]
full_repo_name = f"{username}/{repo_name}"
repo = git.get_repo(full_repo_name)

def get_pr_details(pr_number):
    pr = repo.get_pull(number=pr_number)
    commit_shas = []
    commits = pr.get_commits()
    for c in commits:
        commit_shas.append(c.sha)
    return {
        "title": pr.title,
        "body": pr.body,
        "diff_url": pr.diff_url,
        "author_name": pr.user.login,
        "commits": commit_shas,
    }

def get_commit_details(head_sha):
    commit = repo.get_commit(head_sha)
    changed_files: list[dict[str, Any]] = []
    for f in commit.files:
        changed_files.append({
            "filename": f.filename,
            "status": f.status,
            "additions": f.additions,
            "deletions": f.deletions,
            "changes": f.changes,
            "patch": f.patch,
        })
    return changed_files

def get_file_contents(file_path: str, ref) -> str:
    try:
        kwargs = {"ref": ref} if ref else {}
        content = repo.get_contents(file_path, **kwargs)
    except UnknownObjectException:
        raise FileNotFoundError(f"'{file_path}' not found in {repo_name}")

    # get_contents returns a list when the path is a directory
    if isinstance(content, list):
        raise IsADirectoryError(f"'{file_path}' is a directory, not a file")

    return content.decoded_content.decode("utf-8")

async def add_comment_to_state(ctx, draft_comment):
    current_state = await ctx.get("state")
    current_state["draft_comment"] = draft_comment
    await ctx.set("state", current_state)

# async def add_context_to_state(ctx: Context, key, value):
#     async with ctx.store.edit_state() as ctx_state:
#         ctx_state["state"]["context"][key] = value

async def add_final_review_to_state(ctx, final_review):
    current_state = await ctx.get("state")
    current_state["final_review"] = final_review
    await ctx.set("state", current_state)

def post_final_comment(pr_number: int, final_comment: str) -> str:
    pr = repo.get_pull(number=int(pr_number))
    # Without an `event`, GitHub creates a PENDING (draft) review, and a user can
    # only have one pending review per PR -> 422 on the next attempt. Clear any
    # leftover drafts, then submit the review immediately as a COMMENT.
    for review in pr.get_reviews():
        if review.state == "PENDING":
            review.delete()
    commit = repo.get_commit(pr.head.sha)
    review = pr.create_review(body=final_comment, commit=commit, event="COMMENT")
    return f"Review posted: {review.html_url}"


tools = [
    FunctionTool.from_defaults(get_file_contents),
    FunctionTool.from_defaults(get_pr_details),
    FunctionTool.from_defaults(get_commit_details),
    # add_context_to_state,
]

review_and_posting_agent = FunctionAgent(
    llm=llm,
    name="ReviewAndPostingAgent",
    can_handoff_to=["CommentorAgent", "ContextAgent"],
    description="Generates a final review and posts it to the pull request",
    tools=[add_final_review_to_state, post_final_comment],
    system_prompt="""
        You are the Review and Posting agent. You must use the CommentorAgent to create a review comment. 
        Once a review is generated, you need to run a final check and post it to GitHub.
           - The review must: \n
           - Be a ~200-300 word review in markdown format. \n
           - Specify what is good about the PR: \n
           - Did the author follow ALL contribution rules? What is missing? \n
           - Are there notes on test availability for new functionality? If there are new models, are there migrations for them? \n
           - Are there notes on whether new endpoints were documented? \n
           - Are there suggestions on which lines could be improved upon? Are these lines quoted? \n
         If the review does not meet this criteria, you must ask the CommentorAgent to rewrite and address these concerns. \n
         When you are satisfied, post the review to GitHub.  
    """
)

context_agent = FunctionAgent(
    llm=llm,
    name="ContextAgent",
    description="Gathers the information about a pull request and its context",
    can_handoff_to=["CommentorAgent", "ReviewAndPostingAgent"],
    tools=tools,
    system_prompt="""
        You are the context gathering agent. When gathering context, you MUST gather \n: 
            - The details: author, title, body, diff_url, state, and head_sha; \n
            - Changed files; \n
            - Any requested for files; \n
        Once you gather the requested info, you MUST hand control back to the Commentor Agent. 
    """
)

context = Context(context_agent)

commentor_agent = FunctionAgent(
    llm=llm,
    tools=[add_comment_to_state],
    name="CommentorAgent",
    can_handoff_to=["ContextAgent", "ReviewAndPostingAgent"],
    description="Uses the context gathered by the context agent to draft a pull review comment comment.",
    system_prompt="""
        You are the commentor agent that writes review comments for pull requests as a human reviewer would. \n 
        Ensure to do the following for a thorough review: 
         - Request for the PR details, changed files, and any other repo files you may need from the ContextAgent. 
         - Once you have asked for all the needed information, write a good ~200-300 word review in markdown format detailing: \n
            - What is good about the PR? \n
            - Did the author follow ALL contribution rules? What is missing? \n
            - Are there tests for new functionality? If there are new models, are there migrations for them? - use the diff to determine this. \n
            - Are new endpoints documented? - use the diff to determine this. \n 
            - Which lines could be improved upon? Quote these lines and offer suggestions the author could implement. \n
         - If you need any additional details, you must hand off to the Commentor Agent. \n
         - You must hand off to the ReviewAndPostingAgent once you are done drafting a review. \n
         - You should directly address the author. So your comments should sound like: \n
         "Thanks for fixing this. I think all places where we call quote should be fixed. Can you roll this fix out everywhere?"
    """
)

workflow_agent = AgentWorkflow(
    agents=[context_agent, commentor_agent, review_and_posting_agent],
    root_agent=review_and_posting_agent.name,
    initial_state={
        "gathered_contexts": "",
        "draft_comment": "",
        "final_review": "",
    },
)

async def main():
    query = f"Write a review for PR {os.getenv("PR_NUMBER")}"
    prompt = RichPromptTemplate(query)

    handler = workflow_agent.run(prompt.format())

    current_agent = None
    async for event in handler.stream_events():
        if hasattr(event, "current_agent_name") and event.current_agent_name != current_agent:
            current_agent = event.current_agent_name
            print(f"Current agent: {current_agent}")
        elif isinstance(event, AgentOutput):
            if event.response.content:
                print("\\n\\nFinal response:", event.response.content)
            if event.tool_calls:
                print("Selected tools: ", [call.tool_name for call in event.tool_calls])
        elif isinstance(event, ToolCallResult):
            print(f"Output from tool: {event.tool_output}")
        elif isinstance(event, ToolCall):
            print(f"Calling selected tool: {event.tool_name}, with arguments: {event.tool_kwargs}")


if __name__ == "__main__":
    asyncio.run(main())
    git.close()