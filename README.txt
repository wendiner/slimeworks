slimeworks
by wendiner

[Rules]

Virtually infinite grid. Each cell exists in one of four classes:

0. Empty
1. Barrier
2. Slime
3. Food

The "mass" of a cell is determined by an unsigned char (0-255).
Slime can "move" by splitting its mass into another cell within the Moore neighborhood.
10% of the mass in each division is lost.
For example, a slime cell with a mass of 255 can split into two cells of 100 and 155.

Food must be consumed to regenerate slime. 10% of mass is lost.

Barriers can be "eroded" by adjacent slime cells.
The damage sustained by the barrier cell is 2x the amount of slime mass sacrificed.
For example, a slime cell would need to sacrifice 200 mass to fully destroy an barrier of 100 mass.

Adjacent to the physical grid is a pheromone grid visible to slime cells.
The mass of pheromone cells degrades slowly over time.

Slime cells are not required to do anything, but if they do, it can only be one action in one direction only.

[Program Design] / [Theory]

A slime cell's growth is determined by a neural net. All cells in the same "colony" (simulation) share the same net.
Many colonies are simulated, either in parallel or series.
The models of the colonies that performed the best (according to some heuristic, perhaps growth in mass) are bred to form the models for the next set of simulations.
The probability for certain mutations (deleting a node, adjusting a bias, etc.) are arbitrary.
Ideally, after enough rounds of training, we will arrive at a model that is proficient at fulfilling the rigors of our heuristics.

[Program Design] / [Teacher]

Simulations are overseen by a "teacher" routine.
The Teacher accepts the following input variables:

# of generations,
# of simulations to run in each generation,
# of iterations to run in each simulation,
dimensions of each simulation's grid,
distribution of states in initial grid,
various tweaks for the genetic algorithm.

The Teacher then hands over operation to one of its child simulations.
The flow for these simulations is as follows:

[Program Design] / [Neural Net]

The slime's neural net has the following input nodes:

state of each physical cell in the Moore neighborhood,
mass of each physical cell in the Moore neighborhood,
mass of each pheromone cell in the Moore neighborhood

...and the following output nodes:

mass to sacrifice for each of the physical cells in the Moore neighborhood,
mass to sacrifice for each of the pheromone cells in the Moore neighborhood

Input nodes will never have a value less than 0.0, but output nodes may.
Because slime cells can make only one movement per iteration, only the highest output decision will be taken.
If none are above 0.0, then nothing will happen.

The neural net is a nested linked list containing all nodes except those in the output layer.
Each node is a struct with the following values:

weights for each preceding node,
bias value.

[Program Design] / [Run Loop]

The physical grid is an array of structs (state & mass), while the pheromone grid is simply a char array.
While the physical grid is initialized by an arbitrary randomization function, the pheromone grid starts empty.
For the # of iterations specified by the Teacher routine, each slime cell's neighborhood is plugged into the colony's neural net.
The output of this evaluation function is used to determine the slime's action (if any).
The simulation's rules are applied accordingly.

[Program Design] / [Learning]

When a simulation finishes, it returns a "report" to the Teacher.
This report contains the following information:

the simulation's neural model,
how well the simulation fulfilled the heuristics.

When the entire generation is finished, the teacher takes the highest achieving models and passes them through a "breeding function."
The breeding function combines pairs of models and introduces occasional mutations.
The outputs of the breeding function are the next generation's population.
Repeat from beginning.

[Program Design] / [Implementation]

Simulations are represented as JSON files, containing the slime's neural net model, the initial map, and any relevant settings.
If the simulation is intended to be loaded graphically, these settings will include the default viewing position.
