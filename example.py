from datasets import load_dataset
from dataclasses import dataclass

@dataclass
class Candidate:
  system_prompt: str

  def add_score(self, correct: list[bool]): pass


def get_infinite_dataloader(dataset, batch_size):
  pass

def generate_rollout(): pass
def evaluate_rollout(): pass
def generate_feedbac(): pass
def mutate_prompt(): pass
def select_candidate(): pass

def train_step(dataloader, candidate_pool):
  candidate = select_candidate(candidate_pool)
  minibatch = next(dataloader)

  rollouts, spend = generate_rollout(minibatch, candidate)
  correct = evaluate_rollout(rollouts)
  current_score = sum(correct)
  if len(correct) == current_score: return spend, None  # all examples in the minibatch are correct; cannot optimize
  feedback = generate_feedback(rollouts, scores)

  new_candidate = mutate_prompt(feedback, candidate)
  rollouts, spend = generate_rollout(minibatch, new_candidate)
  correct = evaluate_rollout(rollouts)
  new_score = sum(correct)
  return spend, new_candidate if new_score > current_score else None

def val_step(dataloader, candidate):
  minibatch = next(dataloader)
  rollouts, spend = generate_rollout(minibatch, candidate)
  correct = evaluate_rollout(rollouts)
  candidate.add_score(correct)
  return spend


def main():
  train_split = load_dataset("AI-MO/aimo-validation-aime")['train']
  test_split = load_dataset("MathArena/aime_2025")['train']

  nval = int(len(train_split) * 0.2)
  train_set = train_split.select(range(len(train_split) - nval))
  val_set = train_split.select(range(len(train_split) - nval, len(train_split)))
  test_set = test_split

  # shuffle train set
  train_set.shuffle()
  mini_batch_size = 3
  train_dataloader = get_infinite_dataloader(train_set, mini_batch_size)
  val_dataloader = get_infinite_dataloader(val_set, len(val_set))

  BUDGET = 10
  candidate_pool: list[Candidate] = []
  current_spend = val_step(val_dataloader, new_candidate)
  while current_spend <  BUDGET:
    spend, new_candidate = step(
      train_dataloader=train_dataloader,
      val_dataloader=val_dataloader,
      candidate_pool=candidate_pool,
    )
    current_spend += spend
    if new_candidate is None: continue
    spend = val_step(val_dataloader, new_candidate)
    current_spend += spend
  return get_best_candidate(candidate_pool)


if __name__ == "__main__":
  print(main())
