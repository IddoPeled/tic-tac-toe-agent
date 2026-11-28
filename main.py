from Agent import Agent

agent = Agent()
player = input("what do want to play? [X, O]: ")
while player:
    agent.play(player)
    player = input("what do want to play? [X, O]: ")
print("TY for playing with me!")
