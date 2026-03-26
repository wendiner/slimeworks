document.querySelector("#options").innerHTML = JSON.stringify({ // options for the training system
  numGenerations: 1000, // number of generations to run
  simsPerGen: 100, // number of simulations per generation
  iterationsPerSim: 50, // number of iterations per simulation
  simWidth: 512, // width of the simulation grid
  simHeight: 512, // height of the simulation grid
  barrierDensity: 5,
  foodDensity: 1.5,
  slimeSize: 50
});

var Slime = {
  rules: { // arbitrary ruleset for the automata
    divCost: 1.0, // mass lost when dividing
    foodCost: 0.9, // food lost when consuming
    pherCost: 0.95, // mass lost when emitting pheromones
    breakCost: 0.5, // rate of mass expenditure when breaking barriers
    pherDecay: 0.99 // decay rate for pheromones
  },
  mutationRules: {
    nodeShiftOdds: 5, // odds to change a node's weights & biases
    nodeShiftMag: 0.1, // magnitude of the changes to make
    nodeAdd: 10, // odds to add a new node to a hidden layer
    layerAdd: 20 // odds to add a new hidden layer
  },
  clear_log: () => document.querySelector("#console").innerHTML = "", // clears the textarea "console"
  log: async text => {
    let textarea = document.querySelector("#console");
    textarea.innerHTML = textarea.innerHTML.concat("", text);
    textarea.scrollTop = textarea.scrollHeight;
    await new Promise(r => setTimeout(r, 1));
  }, // logs to the textarea "console"
  SlimeNet: class { // class for the neural network
    constructor(maxLayers, maxNodes, weightMagnitude, biasMagnitude) {
      // input layer is 27 nodes total: state of each physical cell in Moore neighborhood, mass of each physical cell in Moore neighborhood,
      // and the mass of each pheromone cell in the Moore neighborhood.
      // so, the nodes in the first hidden layer always have 27 backward-facing weights
      // there must be a minimum of 1 hidden layer with 1 node
      // the output layer has 16 nodes (directions to interact with)
      // the code isn't very readable but it works fine so who cares?
      this.hiddenLayers = (new Array(Math.ceil(Math.random() * maxLayers))).fill([]).map(() => (new Array(Math.ceil(Math.random() * maxNodes))).fill({}));
      for (let i = 0; i < this.hiddenLayers.length; i++)
        for (let j = 0; j < this.hiddenLayers[i].length; j++)
          this.hiddenLayers[i][j] = {
            weights: (new Array((i === 0) ? 27 : this.hiddenLayers[i - 1].length)).fill(0).map(() => Math.random() * weightMagnitude - weightMagnitude / 2),
            bias: Math.random() * biasMagnitude - biasMagnitude / 2
          };

      this.outputLayer = (new Array(16)).fill({}).map(() => {
        return {
          weights: (new Array(this.hiddenLayers[this.hiddenLayers.length - 1].length)).fill(0).map(() => Math.random() * weightMagnitude - weightMagnitude / 2),
          bias: Math.random() * biasMagnitude - biasMagnitude / 2
        }
      });
    }
    
    plug(inputs) { // plug given values into the input layer and return output node values
      if (inputs === "debug")
        return [0, 1.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
      
      let smoothFactor = 2; // how smooth is the curve?
      let logFunc = (x) => 2 * Math.exp(smoothFactor * x) / (1 + Math.exp(smoothFactor * x)) - 1; // logistic curve (sigmoid function)
      
      let lastLayer = [...inputs]; // copies inputs onto first iteration of lastLayer
      for (let i = 0; i < this.hiddenLayers.length; i++) {
        let sums = (new Array(this.hiddenLayers[i].length)).fill(0);
        for (let j = 0; j < this.hiddenLayers[i].length; j++) {
          for (let k = 0; k < lastLayer.length; k++)
            sums[j] += lastLayer[k] * this.hiddenLayers[i][j].weights[k];
          
          sums[j] -= this.hiddenLayers[i][j].bias;
          sums[j] = logFunc(sums[j]);
        }
        lastLayer = [...sums];
      }
      
      let outputSums = (new Array(this.outputLayer.length)).fill(0);
      for (let i = 0; i < this.outputLayer.length; i++) {
        for (let j = 0; j < this.outputLayer[i].weights.length; j++)
          outputSums[i] += lastLayer[j] * this.outputLayer[i].weights[j];
        
        outputSums[i] -= this.outputLayer[i].bias;
        outputSums[i] = logFunc(outputSums[i]);
      }
      
      return outputSums;
    }
    
    mutate() { // make random changes to the model
      for (let i = 0; i < this.hiddenLayers.length; i++) { // randomly tweak the weights and biases of some fraction of the nodes in our model
        for (let j = 0; j < this.hiddenLayers[i].length; j++) {
          if (Math.floor(Math.random() * Slime.mutationRules.nodeShiftOdds) === 0) {
            this.hiddenLayers[i][j].weights = this.hiddenLayers[i][j].weights.map(e => e += e * Slime.mutationRules.nodeShiftMag * Math.random() - e * Slime.mutationRules.nodeShiftMag / 2);
            this.hiddenLayers[i][j].bias += this.hiddenLayers[i][j].bias * Slime.mutationRules.nodeShiftMag * Math.random() - this.hiddenLayers[i][j].bias * Slime.mutationRules.nodeShiftMag / 2;
          }
        }
        
        if (Math.floor(Math.random() * Slime.mutationRules.nodeAdd) === 0) {
          this.hiddenLayers[i].push({ // add a new node with random weights and bias
            weights: (new Array(i === 0 ? 27 : this.hiddenLayers[i - 1].length)).fill(0).map(() => Math.random() * 5 - 5 / 2), // arbitrary magnitude here
            bias: Math.random() * 5 - 5 / 2
          });
          
          if (i === this.hiddenLayers.length - 1) { // we need to add 1 new weight to each node in the next layer
            for (let i = 0; i < this.outputLayer.length; i++)
              this.outputLayer[i].weights.push(Math.random() * 5 - 5 / 2);
          } else {
            this.hiddenLayers[i + 1] = this.hiddenLayers[i + 1].map(e => {
              return {
                weights: e.weights.concat(Math.random() * 5 - 5 / 2),
                bias: e.bias
              };
            });
          }
        }
      }
        
      for (let i = 0; i < this.outputLayer.length; i++) // now do the exact same thing for the output layer
        if (Math.floor(Math.random() * Slime.mutationRules.nodeShiftOdds) === 0) {
          this.outputLayer[i].weights = this.outputLayer[i].weights.map(e => e += e * Slime.mutationRules.nodeShiftMag * Math.random() - e * Slime.mutationRules.nodeShiftMag / 2);
          this.outputLayer[i].bias += this.outputLayer[i].bias * Slime.mutationRules.nodeShiftMag * Math.random() - this.outputLayer[i].bias * Slime.mutationRules.nodeShiftMag / 2;
        }
      
      if (Math.floor(Math.random() * Slime.mutationRules.layerAdd) === 0) { // if we're adding a new layer, we gotta make sure its nodes have the same number of weights as the previous layer
        this.hiddenLayers.push((new Array(Math.ceil(Math.random() * 5))).fill({}).map(() => {
          return {
            weights: (new Array(this.outputLayer[0].weights.length)).fill(0).map(() => Math.random() * 5 - 5 / 2), // arbitrary magnitude here
            bias: Math.random() * 5 - 5 / 2
          };
        }));
        
        for (let i = 0; i < this.outputLayer.length; i++) // similarly, the output layer's nodes need to have the same number of weights that our newest layer has nodes
          this.outputLayer[i].weights = (new Array(this.hiddenLayers[this.hiddenLayers.length - 1].length)).map(() => Math.random() * 5 - 5 / 2);
      }
    }
  },
	Sim: class {
    constructor(opts) { // creates a new sim using perlin noise
      let width = opts.width;
      let height = opts.height
      this.width = width;
      this.height = height;
      
      this.gridPhys = (new Array(width * height)); // physical grid. unsigned chars
      for (let i = 0; i < this.gridPhys.length; i++)
        this.gridPhys[i] = {
          state: 0, // 0 = empty, 1 = obstacle, 2 = slime, 3 = food
          mass: 0
        };
      this.gridPher = (new Array(width * height)).fill(0); // pheromone grid. also unsigned chars
      
      let barrierPerlin = genPerlinNoise(width, height, 4, 4).pixels.map(e => Math.abs(e.vertGrad)); // perlin noise, except we get the absolute value of each pixel
      let perlinMax = 0;
      for (let i = 0; i < barrierPerlin.length; i++) // find the largest value in the perlin output
        if (barrierPerlin[i] > perlinMax)
          perlinMax = barrierPerlin[i];
      
      for (let i = 0; i < this.gridPhys.length; i++) { // if threshold is reached, replace pixel with barrierDensity
        if (barrierPerlin[i] > perlinMax / opts.barrierDensity) { // "density" isn't entirely accurate but it *is* proportional to the actual density
          this.gridPhys[i].state = 1;
          this.gridPhys[i].mass = Math.floor(barrierPerlin[i] / perlinMax * 255);
        }
      }
      
      // and now we do the same thing again, except for food
          
      let foodPerlin = genPerlinNoise(width, height, 4, 4).pixels.map(e => Math.abs(e.vertGrad));
      perlinMax = 0;
      for (let i = 0; i < foodPerlin.length; i++) {
        if (foodPerlin[i] > perlinMax)
          perlinMax = foodPerlin[i];
      }
      
      for (let i = 0; i < this.gridPhys.length; i++)
        if (foodPerlin[i] > perlinMax / opts.foodDensity)
          this.gridPhys[i] = {
            state: 3,
            mass: Math.floor(foodPerlin[i] / perlinMax * 255)
          };
      
      // finally, we add a square of Slime
      // thank you for joining me, Slime Ross, for this episode of "The Joy of Cellular Automata"
      
      let slimeX = Math.floor(Math.random() * (width - opts.slimeSize)); // x position of the Slime
      let slimeY = Math.floor(Math.random() * (height - opts.slimeSize)); // y position of the slime
      for (let i = 0; i < opts.slimeSize ** 2; i++)
        this.gridPhys[(slimeY + Math.floor(i / opts.slimeSize)) * width + slimeX + i % opts.slimeSize] = {
          state: 2,
          mass: 100
        };
        
      this.firstSlime = this.gridPhys.map(e => e.state).indexOf(2); // first index of slime. need to update each tick
      this.lastSlime = this.gridPhys.map(e => e.state).lastIndexOf(2); // last index of slime
      
      this.population = opts.slimeSize ** 2; // how many slime are alive?
      this.foodEaten = 0; // how much mass have we eaten?
      this.damageDealt = 0; // how much mass have we destroyed?
      
      this.brain = new Slime.SlimeNet(1, 1, 1, 1); // placeholder brain
    }
    
    async step(debug) { // iterates a simulation
      // ok, so there's this issue that I've dubbed "chronological collisions"
      // basically, the order that you interpet pixels is very important.
      // in Conway's Life, you need to have a separate read and write buffer,
      // otherwise you'll get a different frame if you go right-to-left instead of left-to-right.
      // 
      // slimeworks is a more complicated automata and thus requires a more complicated solution
      // for example, let's say two slime cells want to fill the same empty cell, and they want to use
      // different percentages of their biomass to do so.
      //
      // Slime Cell A has a biomass value of 100 and wants to use 50% (50 mass).
      // Slime Cell B has a biomass value of 100 and wants to use 60% (60 mass).
      // This comes to a total "donation" of 110 mass.
      // Empty Cell C already has 240 mass, so the donation would overfill it to 350 mass.
      // 350 - 255 = 95 mass left over.
      // We need to "refund" our donor cells proportionally.
      // Our formula is floor(cell_n_donation / total_donation * leftover),
      // so Cell A would get refunded 43 mass, and Cell B would get refunded 51 mass.
      //
      // That's all well and good, but what if Cell A has a mass near 255, and Cell D wants to donate
      // a lot of mass to it? Now we need to calculate two refunds, and if we do them in the wrong order
      // we'll end up with an improperly filled cell. So we need to make sure we resolve all of a cell's
      // outputs BEFORE we start working on its inputs. This means that our full process should look something
      // like this:
      //
      // 1. Iterate over each slime cell and find the magnitude and direction of its desired interaction (if any)
      // 2. Add the "parent" and "child" cells to a ledger. Each entry needs to contain the cell's index,
      // its old mass, its net change, its inputs, its outputs, and whether or not it has been processed yet (default false).
      // 3. Go through the ledger and resolve each difference in the following manner:
      // 3a. If the cell has any outputs that haven't been processed yet, process them now.
      // 3b. 
      let oldGridPhysState = this.gridPhys.map(e => e.state);
      let oldGridPhysMass = this.gridPhys.map(e => e.mass);
      let oldGridPherMass = [...this.gridPher];
      let check = (ind, arr, xOff, yOff) => { // check if adjacent cell is blank
        let x = ind % this.width + xOff;
        let y = Math.floor(ind / this.width) + yOff;
        if (x >= this.width || x < 0 || y >= this.height || y < 0)
          return 0;
        
        return arr[y * this.width + x];
      };
      
      this.population = 0;
      for (let i = this.firstSlime; i < this.lastSlime + 1; i++) {
        if (oldGridPhysState[i] !== 2) continue; // if not slime, ignore
        
        Slime.startSimPlayer(this.gridPhys, this.gridPher);
        await new Promise(r => setTimeout(r, 50));
        
        this.population++; // increment slime population
        
        let resp = this.brain.plug(debug ? "debug" : [ // I really fucking hate this part
          check(i, oldGridPhysState, -1, -1) * 0.3,
          check(i, oldGridPhysState, 0, -1) * 0.3,
          check(i, oldGridPhysState, 1, -1) * 0.3,
          check(i, oldGridPhysState, -1, 0) * 0.3,
          check(i, oldGridPhysState, 0, 0) * 0.3,
          check(i, oldGridPhysState, 1, 0) * 0.3,
          check(i, oldGridPhysState, -1, 1) * 0.3,
          check(i, oldGridPhysState, 0, 1) * 0.3,
          check(i, oldGridPhysState, 1, 1) * 0.3,
          
          check(i, oldGridPhysMass, -1, -1) / 255,
          check(i, oldGridPhysMass, 0, -1) / 255,
          check(i, oldGridPhysMass, 1, -1) / 255,
          check(i, oldGridPhysMass, -1, 0) / 255,
          check(i, oldGridPhysMass, 0, 0) / 255,
          check(i, oldGridPhysMass, 1, 0) / 255,
          check(i, oldGridPhysMass, -1, 1) / 255,
          check(i, oldGridPhysMass, 0, 1) / 255,
          check(i, oldGridPhysMass, 1, 1) / 255,
          
          check(i, oldGridPherMass, -1, -1) / 255,
          check(i, oldGridPherMass, 0, -1) / 255,
          check(i, oldGridPherMass, 1, -1) / 255,
          check(i, oldGridPherMass, -1, 0) / 255,
          check(i, oldGridPherMass, 0, 0) / 255,
          check(i, oldGridPherMass, 1, 0) / 255,
          check(i, oldGridPherMass, -1, 1) / 255,
          check(i, oldGridPherMass, 0, 1) / 255,
          check(i, oldGridPherMass, 1, 1) / 255
        ]);
        
        let choice = {
          ind: 0,
          record: -1.0
        };
        
        for (let i = 0; i < resp.length; i++) { // find out what the output node with the highest activation is
          if (resp[i] > choice.record) {
            choice.record = resp[i];
            choice.ind = i;
          }
        }
        
        let checkOutput = (off) => { // check to make sure that the given direction isn't out-of-bounds
          let center = i;
          let directions = [
            [-1, -1],
            [0, -1],
            [1, -1],
            [-1, 0],
            [1, 0],
            [-1, 1],
            [0, 1],
            [1, 1]
          ];
          
          let x = center % this.width + directions[off][0];
          let y = Math.floor(center / this.width) + directions[off][1];
          if (x >= this.width || x < 0 || y >= this.height || y < 0) {
            return "off_screen";
          } else {
            return y * this.width + x;
          }
        };
        
        if (choice.record > 0 && checkOutput(choice.ind % 8) !== "off_screen") {
          let split = Math.floor(oldGridPhysMass[i] * choice.record); // amount to subtract from parent cell
          if (Math.floor(choice.ind / 8) === 0) { // if interacting with physical grid...
            let addAmount, newMass, subAmount;
            switch (oldGridPhysState[checkOutput(choice.ind % 8)]) {
              case 0: // if target cell is empty
                addAmount = Math.floor(split * Slime.rules.divCost);
                newMass = oldGridPhysMass[checkOutput(choice.ind % 8)] + addAmount;
                subAmount = 0;
                
                if (newMass <= 255) {
                  this.gridPhys[checkOutput(choice.ind % 8)].state = 2;
                  this.gridPhys[checkOutput(choice.ind % 8)].mass = newMass;
                  subAmount = split;
                } else {
                  this.gridPhys[checkOutput(choice.ind % 8)].state = 2;
                  this.gridPhys[checkOutput(choice.ind % 8)].mass = 255;
                  subAmount = split - (newMass - 255);
                }
                
                this.gridPhys[i].mass -= subAmount; // subtract
                if (this.gridPhys[i].mass <= 0) { // if cell is depleted, change its state to empty
                  this.gridPhys[i].state = 0;
                  this.gridPhys[i].mass = 0;
                }
                break;
              case 1: // if target cell is barrier
                this.gridPhys[checkOutput(choice.ind % 8)].mass -= Math.floor(split * Slime.rules.breakCost); // break barrier
                this.damageDealt += Math.floor(split * Slime.rules.breakCost); // update stats
                if (this.gridPhys[checkOutput(choice.ind % 8)].mass === 0) { // if barrier is destroyed, but mass is exactly 0
                  this.gridPhys[checkOutput(choice.ind % 8)].state = 0; // set barrier to empty
                } else if (this.gridPhys[checkOutput(choice.ind % 8)].mass < 0) { // if damaged beyond empty
                  this.gridPhys[checkOutput(choice.ind % 8)].state = 2; // set state to slime
                  this.gridPhys[checkOutput(choice.ind % 8)].mass = Math.abs(this.gridPhys[checkOutput(choice.ind % 8)].mass); // set mass to overflow damage
                  if (this.gridPhys[checkOutput(choice.ind % 8)].mass > 255)
                    this.gridPhys[checkOutput(choice.ind % 8)].mass = 255;
                }
                
                this.gridPhys[i].mass -= split; // subtract
                if (this.gridPhys[i].mass <= 0) { // if cell is depleted, change its state to empty
                  this.gridPhys[i].state = 0;
                  this.gridPhys[i].mass = 0;
                }
                break;
              case 2: // if target cell is also slime
                addAmount = Math.floor(split * Slime.rules.divCost);
                newMass = oldGridPhysMass[checkOutput(choice.ind % 8)] + addAmount;
                subAmount = 0;
                
                if (newMass <= 255) {
                  this.gridPhys[checkOutput(choice.ind % 8)].mass = newMass;
                  subAmount = split;
                } else {
                  this.gridPhys[checkOutput(choice.ind % 8)].mass = 255;
                  subAmount = split - (newMass - 255);
                }
                
                this.gridPhys[i].mass -= subAmount; // subtract
                if (this.gridPhys[i].mass <= 0) { // if cell is depleted, change its state to empty
                  this.gridPhys[i].state = 0;
                  this.gridPhys[i].mass = 0;
                }
                break;
              case 3: // if target is food
                let foodSplit = Math.floor(oldGridPhysMass[checkOutput(choice.ind % 8)] * choice.record); // amount of food to consume
                this.foodEaten += foodSplit; // update stats
                this.gridPhys[i].mass += Math.floor(foodSplit * Slime.rules.foodCost); // increase mass proportionally
                if (this.gridPhys[i].mass > 255)
                  this.gridPhys[i].mass = 255;
                
                this.gridPhys[checkOutput(choice.ind % 8)].mass -= foodSplit; // decrease food mass
                if (this.gridPhys[checkOutput(choice.ind % 8)].mass <= 0) {
                  this.gridPhys[checkOutput(choice.ind % 8)].state = 2;
                  this.gridPhys[checkOutput(choice.ind % 8)].mass = Math.abs(this.gridPhys[checkOutput(choice.ind % 8)].mass);
                } else if (this.gridPhys[checkOutput(choice.ind % 8)].mass === 0)
                  this.gridPhys[checkOutput(choice.ind % 8)].state = 0;
            }
            console.log(this.gridPhys[i - 512]);
          } else { // if interacting with pheromone grid...
            this.gridPher[checkOutput(choice.ind % 8)] += Math.floor(split * Slime.rules.pherCost);
            if (this.gridPher[checkOutput(choice.ind % 8)] > 255)
              this.gridPher[checkOutput(choice.ind % 8)] = 255;
            
            this.gridPhys[i].mass -= split; // subtract
            if (this.gridPhys[i].mass <= 0) { // if cell is depleted, change its state to empty
              this.gridPhys[i].state = 0;
              this.gridPhys[i].mass = 0;
            }
          }
        }
      }
      
      this.firstSlime = this.gridPhys.map(e => e.state).indexOf(2); // first index of slime. need to update each tick
      this.lastSlime = this.gridPhys.map(e => e.state).lastIndexOf(2); // last index of slime
      
      for (let i = 0; i < this.gridPher.length; i++) { // decay pheromones
        if (this.gridPher[i] < 0)
          this.gridPher[i] = 0;
        
        if (this.gridPher[i] > 0)
          this.gridPher[i] = Math.floor(this.gridPher[i] * Slime.rules.pherDecay);
      }
    }
	},
  startSimPlayer: async (physData, pherData) => {
    let can1 = document.querySelector("#physDisplay");
    let ctx1 = can1.getContext("2d");
    
    let img = ctx1.createImageData(can1.width, can1.height);
    for (let i = 0; i < img.data.length; i++) {
      let cell = physData[Math.floor(i / 4)];
      img.data[i] = (cell.state === 0 || (i + 1) % 4 === 0 || (i + 1) % 4 === cell.state) ? 255 : (255 - cell.mass);
      // is the above line readable? no.
      // is it efficient? maybe? I really don't know
      // regardless, it's the shortest way I can think of to make the effect work
      // white == empty, red == barrier, green == slime, blue == food
      // saturation == mass
    }
    
    ctx1.putImageData(img, 0, 0);
    
    // and now we draw the pheromone grid
    
    let can2 = document.querySelector("#pherDisplay");
    let ctx2 = can2.getContext("2d");
    
    img = ctx2.createImageData(can2.width, can2.height);
    for (let i = 0; i < img.data.length; i++)
      img.data[i] = ((i + 1) % 4 === 0) ? 255 : pherData[Math.floor(i / 4)];
    
    ctx2.putImageData(img, 0, 0);
  },
  startTraining: async presetBrain => {
    Slime.clear_log();
    await Slime.log("Starting training...\n");
    let tOpts = JSON.parse(document.querySelector("#options").innerHTML);
    let testSims = (new Array(tOpts.simsPerGen)).fill({}).map(() => new Slime.Sim({ // create the first batch using the options from the DOM
      width: tOpts.simWidth,
      height: tOpts.simHeight,
      barrierDensity: tOpts.barrierDensity,
      foodDensity: tOpts.foodDensity,
      slimeSize: tOpts.slimeSize
    }));
    
    if (presetBrain) // if loading a preset brain, use its weights instead
      for (let i = 0; i < testSims.length; i++) {
        testSims[i].brain.hiddenLayers = JSON.parse(JSON.stringify(presetBrain.hiddenLayers));
        testSims[i].brain.outputLayer = JSON.parse(JSON.stringify(presetBrain.outputLayer));
      }
    
    await Slime.log("First generation spawned!\n");
    let genBest = {
      record: 0,
      holder: 0,
      replays: []
    };
    
    for (let i = 0; i < tOpts.numGenerations; i++) {
      genBest.record = 0;
      
      for (let j = 0; j < testSims.length; j++) {
        let lifespan = 0;
        
        while (testSims[j].population > 1000 && lifespan < tOpts.iterationsPerSim) {
          testSims[j].step();
          lifespan++;
        }
        
        if (testSims[j].population > genBest.record) {
          genBest.record = testSims[j].population;
          genBest.holder = j;
        }
        
        await Slime.log(`Generation ${i}: ${j}/${tOpts.simsPerGen - 1} dead\n`);
      }
      
      let bestBrain = {
        hiddenLayers: JSON.parse(JSON.stringify(testSims[genBest.holder].brain.hiddenLayers)),
        outputLayer: JSON.parse(JSON.stringify(testSims[genBest.holder].brain.outputLayer))
      };
      await Slime.log(`Brain Report: ${bestBrain.hiddenLayers.length} hidden layers. ${bestBrain.hiddenLayers.map((e, i) => `${e.length} nodes on layer ${i}, `).join(" ")}\n`);
      
      await Slime.log(`Mass of barriers damaged: ${testSims[genBest.holder].damageDealt}\nMass of food consumed: ${testSims[genBest.holder].foodEaten}\n`);
      
      Slime.startSimPlayer(testSims[genBest.holder].gridPhys, testSims[genBest.holder].gridPher);
      genBest.replays.push(testSims[genBest.holder].gridPhys);
      
      testSims = (new Array(tOpts.simsPerGen)).fill({}).map(() => new Slime.Sim({
        width: tOpts.simWidth,
        height: tOpts.simHeight,
        barrierDensity: tOpts.barrierDensity,
        foodDensity: tOpts.foodDensity,
        slimeSize: tOpts.slimeSize
      }));
      
      for (let i = 0; i < testSims.length; i++) {
        testSims[i].brain.hiddenLayers = JSON.parse(JSON.stringify(bestBrain.hiddenLayers));
        testSims[i].brain.outputLayer = JSON.parse(JSON.stringify(bestBrain.outputLayer));
        testSims[i].brain.mutate();
        console.log(testSims[i].brain);
      }

      await Slime.log(`Generation #${i} dead. Population record ${genBest.record} in ${tOpts.iterationsPerSim} turns.\n`);
    }
    
    await Slime.log(`Training complete. Population record: ${genBest.record} in ${tOpts.iterationsPerSim} turns.`);
  }
};

document.querySelector("#startTraining").addEventListener("click", e => {
  Slime.startTraining();
});

document.querySelector("#loadBrain").addEventListener("change", async e => {
  let file = e.target.files[0];
  let fr = new FileReader();
  let fr_handler = async ev => {
    fr.removeEventListener("load", fr_handler);
    let loadedBrain = JSON.parse(fr.result);
    Slime.log("Brain file loaded successfully!");
    switch (document.querySelector("#loadOption").value) {
      case "train":
        Slime.startTraining(loadedBrain);
        break;
        
      case "run":
        await Slime.log("Running simulation...\n");
        let tOpts = JSON.parse(document.querySelector("#options").innerHTML);
        let testSim;
        let mapGood = false;
        
        while (!mapGood) {
          testSim = new Slime.Sim({
            width: tOpts.simWidth,
            height: tOpts.simHeight,
            barrierDensity: tOpts.barrierDensity,
            foodDensity: tOpts.foodDensity,
            slimeSize: tOpts.slimeSize
          });
          
          Slime.startSimPlayer(testSim.gridPhys, testSim.gridPher);
          
          await Slime.log("Is this map ok? (y/n)\n");
          await new Promise(r => {
            let keyHandler = e => {
              let key = e.key.toLowerCase();
              if (key === "y") {
                mapGood = true;
                r();
              } else if (key === "n")
                r();
            };
            
            document.addEventListener("keyup", keyHandler);
          });
        }
        
        testSim.brain.hiddenLayers = JSON.parse(JSON.stringify(loadedBrain.hiddenLayers));
        testSim.brain.outputLayer = JSON.parse(JSON.stringify(loadedBrain.outputLayer));
        
        while (true) {
          Slime.startSimPlayer(testSim.gridPhys, testSim.gridPher);
          console.log(testSim.gridPhys.reduce((a, c) => a + ((c.state === 2) ? c.mass : 0), 0));
          await testSim.step(true);
          await new Promise(r => setTimeout(r, 1000));
        }
        
        await Slime.log("Simulation finished!");
        break;
        
      case "test":
        let testBrain = new Slime.SlimeNet(1, 1, 1, 1);
        testBrain.hiddenLayers = JSON.parse(JSON.stringify(loadedBrain.hiddenLayers));
        testBrain.outputLayer = JSON.parse(JSON.stringify(loadedBrain.outputLayer));
        console.log(testBrain.plug([
          3, 3, 3,
          3, 2, 2,
          3, 2, 2,
          
          255, 255, 255,
          255, 255, 255,
          255, 255, 255,
          
          0, 0, 0,
          0, 0, 0,
          0, 0, 0
        ].map((e, i) => e * (i > 8 ? 1 / 255 : 0.3))));
    }
    
  };
  
  fr.addEventListener("load", fr_handler);
  fr.readAsText(file);
});