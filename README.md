# Artificial Life NPC — Proof of Concept

## 1. Project Goal

Build a very small 2D artificial-life simulation where a simple autonomous organism learns to survive.

The first organism is intentionally minimal:

- represented visually as a circle / amoeba;
- can move freely in 2D;
- has limited perception;
- has an internal energy level;
- loses energy over time and through movement;
- can detect nearby food;
- can consume small energy dots;
- dies when energy reaches zero;
- learns behaviour from interaction with the environment rather than from a large set of hard-coded behavioural rules.

The initial goal is **not** to build a game and not to build a complex AI character.

The goal is to create the smallest possible environment in which purposeful survival behaviour can emerge.

A successful first milestone is:

> A locally trained model that can control one simple organism and reliably find and consume food well enough to survive longer than a random-moving organism.

---

# 2. Core Concept

The simulation should follow this loop:

```text
WORLD
  ↓
SENSES
  ↓
INTERNAL STATE
  ↓
BRAIN / POLICY
  ↓
ACTION
  ↓
WORLD CHANGES
  ↓
NEW OBSERVATION
```

Conceptually:

```text
+---------------------------------------+
|                                       |
|      • food                           |
|                                       |
|                       • food          |
|                                       |
|             ○ organism                |
|                                       |
|                               • food  |
+---------------------------------------+
```

The organism should not have access to the complete world state.

It should only know what its sensors and internal state provide.

Example observation:

```text
energy = 0.42

sensor_1_type = empty
sensor_1_distance = 1.0

sensor_2_type = food
sensor_2_distance = 0.37

sensor_3_type = wall
sensor_3_distance = 0.82
```

Example action:

```text
move_x = -0.35
move_y = +0.71
```

The simulation then applies the action and returns:

```text
next_observation
reward
terminated
info
```

---

# 3. Main Design Principle

Do not directly program behaviour such as:

```text
IF hungry:
    find nearest food
```

for the learning organism.

Instead, create environmental consequences:

- energy decreases over time;
- movement costs some energy;
- eating food increases energy;
- running out of energy causes death.

The agent should learn that certain sensory situations and actions tend to improve survival.

A separate scripted organism may be implemented as a **baseline/control agent**.

Example scripted baseline:

```text
IF food visible:
    move toward nearest visible food
ELSE:
    wander
```

This agent is useful for validating the simulation and comparing trained behaviour against something deterministic.

---

# 4. Recommended First AI Approach

Use local reinforcement learning.

Recommended starting tools:

- Python
- Gymnasium-style environment API
- Stable-Baselines3
- PPO as the initial reinforcement-learning algorithm

Do **not** use an external LLM API for the first organism.

Reasons:

- the organism only needs small numeric observations and actions;
- reinforcement learning is better suited to learning survival behaviour;
- training can run entirely locally;
- no per-request API cost;
- inference after training should be very lightweight.

The trained policy should be saved locally and loadable independently from training.

Example model progression:

```text
amoeba_v0
random behaviour

amoeba_v1
moves toward visible food

amoeba_v2
explores when food is not visible

amoeba_v3
uses movement more efficiently

amoeba_v4
handles hazards
```

Keep old checkpoints/models so behaviour can be compared between versions.

---

# 5. First World

Keep the initial world extremely simple.

## World properties

- rectangular 2D space;
- fixed or configurable width and height;
- organism position `(x, y)`;
- organism movement vector;
- food represented as points/circles;
- collision radius for organism and food;
- configurable number of food items;
- food respawns at random locations after consumption;
- world boundaries initially act as walls.

Do not implement complex physics.

A movement step can simply be:

```text
new_x = x + action_x * movement_speed
new_y = y + action_y * movement_speed
```

Clamp or block movement at boundaries.

---

# 6. Organism

Initial organism state:

```text
position_x
position_y
energy
alive
```

Possible configuration:

```text
max_energy
initial_energy
base_energy_decay
movement_energy_cost
food_energy_gain
movement_speed
vision_range
```

Do not add health, temperature, fear, reproduction, etc. in version 1.

Those are future extensions.

---

# 7. Perception

Avoid giving the organism global coordinates of all food.

Avoid image/pixel-based computer vision for the PoC.

Use cheap numeric sensors.

Preferred first implementation:

## Radial sensory rays

Example:

```text
              |
          \   |   /
            \ | /
        ----- ○ -----
            / | \
          /   |   \
              |
```

Possible initial configuration:

- 8, 12, or 16 rays;
- fixed field around the organism;
- each ray has a maximum range;
- sensor reports nearest detected object.

Possible detected object types:

```text
nothing
food
wall
```

A sensor can provide normalized values such as:

```text
object_type
distance
```

Alternatively, encode each class as separate numeric channels.

Example:

```text
ray_1_food = 0
ray_1_wall = 1
ray_1_distance = 0.74
```

The observation should also include current normalized energy.

Later, orientation and velocity may be included if useful.

---

# 8. Action Space

Prefer continuous 2D movement.

Example:

```text
action = [move_x, move_y]
```

where each component is:

```text
-1.0 ... +1.0
```

Normalize the movement vector if necessary so diagonal movement is not faster than horizontal/vertical movement.

Alternative discrete movement may be used for debugging:

```text
up
down
left
right
do_nothing
```

But continuous movement is the preferred eventual PoC behaviour.

---

# 9. Energy and Survival

Energy is the first biological need.

Example rules:

```text
energy -= base_decay_per_step
energy -= movement_cost
```

When food is consumed:

```text
energy += food_energy_gain
energy = min(energy, max_energy)
```

When:

```text
energy <= 0
```

the organism dies and the episode ends.

The system should make it possible for behaviour to emerge from this internal need.

---

# 10. Reward Design

Start simple.

Possible first reward design:

```text
small positive reward for remaining alive
positive reward for eating food
negative reward for death
small movement/energy penalty through environment dynamics
```

Do not over-engineer reward shaping initially.

The project should test whether the organism can learn survival-oriented behaviour without directly rewarding every desired movement.

Reward values must be configuration parameters, not hard-coded magic numbers spread across the codebase.

Keep statistics so reward changes can be compared.

---

# 11. Training vs Watching

Training and visualization must be separate modes.

## Watch mode

Human-readable real-time simulation:

```text
30–60 visual frames per second
```

Used to inspect one trained organism.

## Training mode

No visual rendering.

The environment runs as fast as the CPU allows, subject to explicit safety limits.

There is no need to wait for real-world time.

Example:

```text
one simulation step
one decision
next simulation step
```

Thousands or more simulated interactions may occur per real second depending on hardware and implementation.

The simulated biological timescale is independent of real time.

---

# 12. Parallel Environments

The architecture should allow multiple independent copies of the environment to run during training.

Example:

```text
Environment 1
Environment 2
Environment 3
...
Environment N
```

Each environment generates experience for the same policy.

However:

**Do not enable large-scale parallelism by default.**

Start with:

```text
1 environment
```

Then allow the user to explicitly increase it.

Example configurable values:

```text
num_envs = 1
2
4
8
...
```

The application must never automatically decide to use all available CPU cores.

---

# 13. Hardware Safety — Critical Requirement

The project must be designed so training cannot unintentionally monopolize or overheat the PC.

Training should be **safe and controllable by default**.

## Default behaviour

Training must NOT start automatically when the application launches.

The user must explicitly start training.

Default settings should be conservative.

Example philosophy:

```text
num_envs = 1
limited CPU threads
GPU disabled unless explicitly enabled
finite training steps
finite runtime
periodic checkpoints
```

---

# 14. CPU Usage Controls

Provide explicit configuration for maximum CPU use.

At minimum support:

```text
max_cpu_threads
num_envs
```

Do not default to all logical CPU cores.

Prefer a conservative default such as:

```text
max_cpu_threads = 2
```

or otherwise clearly below total system capacity.

Where relevant, limit numerical-library worker threads as well.

Examples that may need controlling:

```text
OMP_NUM_THREADS
MKL_NUM_THREADS
torch.set_num_threads(...)
```

Implementation should avoid hidden thread multiplication where:

```text
multiple environments
×
PyTorch threads
×
BLAS threads
```

accidentally consumes the entire CPU.

Document actual thread behaviour.

---

# 15. GPU Use

GPU is optional for the first PoC.

The first version should be able to train on CPU.

Default:

```text
device = cpu
```

If GPU support is added later:

```text
device = auto / cuda
```

must require explicit configuration.

Do not assume that a GPU is always faster for this small environment.

---

# 16. Training Limits

Every training run must have hard stop conditions.

Support at least:

```text
max_training_steps
max_training_minutes
max_episodes
```

A training run should terminate when any configured hard limit is reached.

Example safe development run:

```text
max_training_steps = 100_000
max_training_minutes = 10
```

These values are examples only and should be configurable.

Never implement:

```text
while True:
    train()
```

without an externally enforced stop condition.

---

# 17. Emergency Stop / Abort

The user must be able to stop training at any time.

Minimum requirements:

## Terminal mode

`Ctrl+C` must stop training cleanly.

Handle interruption so the application:

1. stops collecting new steps;
2. saves a final emergency checkpoint if possible;
3. closes worker processes;
4. closes environments;
5. exits without leaving orphan processes.

## GUI mode, later

Provide a clear:

```text
STOP TRAINING
```

button.

The stop request should be checked frequently and should not wait until a very long training batch completes.

Do not make the UI thread responsible for the training workload.

---

# 18. Pause / Resume

Prefer support for:

```text
pause
resume
stop
```

Training should be resumable from a saved checkpoint where practical.

At minimum:

```text
save model
load model
continue training
```

must be supported.

---

# 19. Checkpointing

Save training checkpoints periodically.

Configuration:

```text
checkpoint_every_steps
checkpoint_directory
max_checkpoints_to_keep
```

Suggested naming:

```text
models/
    amoeba_000100.zip
    amoeba_000200.zip
    amoeba_000300.zip
```

Also save training metadata/configuration with the model so a run can be reproduced.

Include:

```text
environment settings
reward settings
model settings
seed
training steps
timestamp
software versions if practical
```

---

# 20. Monitoring During Training

Training should continuously report useful but lightweight information.

Example:

```text
elapsed time
training steps
episodes completed
average episode length
average reward
average food consumed
average survival time
current number of environments
CPU device / GPU device
```

Where practical, also display current process CPU and memory use.

System temperature monitoring may be added as an optional feature, but should not be assumed to work consistently on every operating system/hardware combination.

Do not rely on temperature monitoring as the primary safety mechanism.

Primary safety comes from:

```text
limited threads
limited parallel environments
limited runtime
limited training steps
manual abort
```

---

# 21. Optional Resource Guard

Design the code so a later resource guard can be added.

Possible configurable policies:

```text
stop if process RAM exceeds X GB
pause/stop if CPU load stays above threshold
stop if optional temperature source exceeds threshold
```

These should be optional safety layers, not required for the first successful PoC.

If hardware temperature data is unavailable, the application should continue using the standard resource limits rather than failing.

---

# 22. Reproducibility

Support deterministic random seeds where possible.

Configuration:

```text
seed = 12345
```

The following should use the seeded random generator:

```text
initial organism position
food placement
environment randomness
training randomness where supported
```

This makes behavioural comparisons easier.

---

# 23. Baseline Agents

Implement at least two non-learning baselines.

## Random agent

Chooses random movement.

Purpose:

- verifies environment;
- establishes minimum survival performance.

## Scripted food-seeking agent

Example:

```text
IF food detected:
    move toward detected food
ELSE:
    wander
```

Purpose:

- validates sensors;
- validates movement;
- establishes an approximate upper reference for a simple task.

Do not use the scripted behaviour inside the RL agent.

---

# 24. Evaluation

Training performance and evaluation performance must be separated.

Periodically run evaluation episodes with learning disabled.

Track:

```text
mean survival time
mean episode length
mean food consumed
mean reward
death rate
```

Compare:

```text
random baseline
scripted baseline
trained policy
```

A first PoC should be considered successful if the trained agent consistently performs materially better than random movement.

---

# 25. Suggested Project Modes

Provide simple commands or entry points such as:

```text
run_random
run_scripted
train
evaluate
watch
```

Example conceptual CLI:

```bash
python main.py train
python main.py watch --model models/amoeba_best.zip
python main.py evaluate --model models/amoeba_best.zip
python main.py random
python main.py scripted
```

Exact command structure may be chosen by Codex.

---

# 26. Configuration

Keep important parameters in one configuration location.

Possible structure:

```text
config/
    environment.yaml
    training.yaml
```

or equivalent Python/dataclass configuration.

Parameters should include:

## World

```text
width
height
food_count
food_radius
food_respawn
```

## Organism

```text
radius
movement_speed
max_energy
initial_energy
base_energy_decay
movement_energy_cost
food_energy_gain
```

## Sensors

```text
vision_range
sensor_count
```

## Training

```text
algorithm
learning_rate
num_envs
max_cpu_threads
device
max_training_steps
max_training_minutes
checkpoint_interval
seed
```

## Rewards

```text
survival_reward
food_reward
death_penalty
```

---

# 27. Code Architecture

Keep simulation logic independent from rendering and AI training.

Suggested modules:

```text
src/
    world/
        environment.py
        organism.py
        food.py
        sensors.py

    agents/
        random_agent.py
        scripted_agent.py
        rl_agent.py

    training/
        train.py
        evaluate.py
        callbacks.py
        safety.py

    rendering/
        viewer.py

    config/
        ...

main.py
README.md
```

The exact structure can change, but separation of responsibilities is important.

Most importantly:

```text
simulation != renderer
simulation != trainer
trainer != viewer
```

The environment should run completely headless.

---

# 28. Rendering

Rendering is primarily for observation, not training.

Keep graphics simple.

Possible library:

```text
pygame
```

or another lightweight 2D option.

Visualize:

```text
organism
food
world boundaries
sensor rays optionally
energy bar/text
current model name
```

Provide a debug toggle for sensors.

Training must be able to run with rendering completely disabled.

---

# 29. Development Order

Codex should build the system incrementally.

## Milestone 1 — World

Create:

- 2D world;
- organism circle;
- food dots;
- movement;
- collisions;
- energy;
- eating;
- death;
- reset.

No AI.

---

## Milestone 2 — Sensors

Implement limited perception.

Show sensor rays in debug visualization.

Verify that:

- visible food is detected;
- distant food is not detected;
- walls are detected;
- sensor output is normalized.

---

## Milestone 3 — Baseline agents

Implement:

- random agent;
- scripted food-seeking agent.

Collect survival statistics.

---

## Milestone 4 — Gymnasium environment

Expose:

```text
observation_space
action_space
reset()
step()
```

Add automated environment checks/tests.

---

## Milestone 5 — RL training

Add Stable-Baselines3 PPO.

Start with:

```text
1 environment
CPU
small network
short finite run
```

Verify:

```text
training starts
training stops
Ctrl+C works
checkpoint works
model reload works
```

before attempting longer runs.

---

## Milestone 6 — Evaluation

Compare:

```text
random
scripted
trained
```

Record food consumed and survival time.

---

## Milestone 7 — Watch trained organism

Load a trained model in the graphical viewer.

Run inference only.

Display:

```text
energy
food eaten
survival time
```

---

## Milestone 8 — Controlled scaling

Only after everything above is stable:

- increase training steps;
- try 2–4 parallel environments;
- benchmark CPU usage;
- compare training speed;
- optionally test GPU.

Never jump directly to maximum hardware utilization.

---

# 30. Future Behaviour

Do not implement these in the first PoC, but keep the architecture extensible.

Possible future internal states:

```text
health
temperature
fear
pain
reproduction drive
curiosity
social needs
```

Possible environmental objects:

```text
poison
predators
shelter
heat
cold
other organisms
```

Possible learned trade-offs:

```text
food vs danger
exploration vs energy conservation
risk vs starvation
```

---

# 31. Memory

The first policy may be memoryless.

It receives only the current observation.

Later, behaviour such as:

> remember where food was seen previously

may require a stateful/recurrent policy or explicit memory.

Do not assume that simply training a memoryless model longer will produce real memory.

Memory should be introduced as a separate experimental milestone.

---

# 32. Curriculum Learning

Future behaviour should preferably be introduced gradually.

Possible progression:

```text
Stage 1
movement

Stage 2
visible food

Stage 3
food outside initial vision

Stage 4
hazards

Stage 5
food vs danger

Stage 6
memory

Stage 7
other organisms
```

Keep working checkpoints between stages.

Do not immediately create one very complicated environment.

---

# 33. Evolution / Neuroevolution — Future Experiment

A later branch of the project may explore actual evolutionary selection.

Concept:

```text
create population
        ↓
run organisms
        ↓
measure survival / reproduction
        ↓
select successful organisms
        ↓
mutate/crossover policies
        ↓
next generation
```

This is distinct from standard reinforcement learning.

Do not implement evolution in the first PoC.

The initial architecture should simply avoid making future population-based experiments unnecessarily difficult.

---

# 34. Multi-Agent World — Future Experiment

Eventually multiple organisms may share one environment.

Potential behaviours:

```text
competition
cooperation
predation
territorial behaviour
communication
reproduction
```

This will require substantially more complexity.

Possible future tooling may include PettingZoo or another multi-agent environment interface.

Not part of the initial PoC.

---

# 35. LLMs — Possible Much Later

Do not use GPT/Claude/Gemini-style APIs to control the first organism.

LLMs may become useful only if future agents require:

```text
symbolic concepts
language
high-level planning
social communication
long-horizon reasoning
```

For the first artificial organism, a small local reinforcement-learning policy is more appropriate.

---

# 36. Performance Philosophy

Optimize only after the simple version works.

Priority order:

```text
correctness
↓
observability
↓
safe execution
↓
learning
↓
performance
↓
scale
```

Avoid premature complexity such as:

```text
GPU kernels
complex physics
pixel vision
huge neural networks
thousands of environments
```

The first environment should remain computationally cheap.

---

# 37. Safety Philosophy

This project should treat training as a controlled experiment, not as a process that owns the machine.

The user must always remain in control.

Required principles:

```text
training is opt-in
finite runs by default
CPU-first
conservative worker count
clear resource configuration
manual abort
clean Ctrl+C handling
periodic checkpoints
no uncontrolled infinite loops
no automatic use of every CPU core
no automatic GPU use
headless training
separate inference/watch mode
```

Whenever speed and safety conflict, choose safety by default and allow the user to explicitly increase resource usage.

---

# 38. First Practical Definition of Done

The PoC is complete when all of the following work:

- [ ] A simple rectangular 2D world exists.
- [ ] One amoeba can move.
- [ ] Food dots exist and respawn.
- [ ] The amoeba has energy.
- [ ] Energy decreases.
- [ ] Eating increases energy.
- [ ] Zero energy causes death/reset.
- [ ] The amoeba has limited numeric perception.
- [ ] A random agent works.
- [ ] A scripted food-seeking agent works.
- [ ] The environment follows Gymnasium conventions.
- [ ] PPO can train locally.
- [ ] Training works on CPU.
- [ ] Training has a finite step/time limit.
- [ ] CPU threads/environment count are configurable.
- [ ] Training can be aborted with Ctrl+C.
- [ ] No orphan worker processes remain after abort.
- [ ] Periodic checkpoints are saved.
- [ ] A saved model can be loaded.
- [ ] Evaluation compares random vs trained behaviour.
- [ ] A trained organism can be watched in the 2D viewer.
- [ ] Training never starts automatically.
- [ ] Default settings are deliberately conservative.

---

# 39. Codex Instruction

Start with the smallest safe implementation.

Do not attempt to build the entire future artificial-life system at once.

Before adding reinforcement learning:

1. make the world deterministic and testable;
2. verify movement;
3. verify energy;
4. verify food;
5. verify perception;
6. verify random and scripted agents.

Before increasing training load:

1. verify Ctrl+C shutdown;
2. verify hard time/step limits;
3. verify checkpointing;
4. verify process cleanup;
5. verify conservative CPU usage.

Only then add longer training runs and parallel environments.

The main research question of the first version is:

> Can a very small locally trained agent, using only limited perception and internal energy, learn behaviour that allows it to find food and survive better than random movement?

Keep the implementation simple enough that this question remains easy to observe and measure.
