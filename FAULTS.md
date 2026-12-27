# What is wrong with it, by its own admission

The team kept this list itself, and these are its words. The engine is a drawing with sums behind it. It was never made and never fired. Nobody outside the team has checked it.

## Said plainly
- **The cooled walls would melt.** At the chosen 40 bar the estimate puts the hottest outer wall at about 1,560 K and the inner wall at about 2,080 K.
  Copper melts near 1,350 K. The turbines need that same heat, so the closed power cycle fails with it. Nothing in the drawing solves this.
  A real one would need film cooling, a heat-resistant coating, or another power cycle.
- **The pump figures do not match the drawn pumps.** The estimates assume larger pump and turbine wheels than the ones in the model.
- **Injector: the 208 posts and 208 cups cannot be fitted.** Small fins near the end of each post are wider than the hole they must pass.
  Found by the assembly test. Left as it is and marked as a fault.
- **More parts that do not go in, found by the same test after the design was frozen:** bolts at eleven pipe joints cannot be drawn out past the pipe
  beside them; the housings of both steering actuators (the key groove stops 0.9 mm too early); eight webs and sixteen nuts in the plug (about 0.2 mm too tight).
  With the injector posts that makes 289 parts in 17 steps marked as faults.
- **The assembly order is only partly proven.** 3,048 of 4,908 parts are proven to slide or screw in over their whole way. 551 are "not proven": blocked in
  this order, though another order may free them. The order on the engine itself was set by hand and corrected by the test; the full computer search did not finish.
- **294 of the unique parts are not explained** (injector, structure, oxygen pump). A safety filter stopped those write-ups while the team worked, and it was not worked around, so there is nothing to publish for them.
- **Size rules for the detonation ring** are not known at these conditions.
- No source behind the formulas could be opened, only found by search. Each figure says so.

## Weak spots in the model
- Main pipe bends are as tight as 0.8 pipe diameters. The ports are too close together for more. That is a fault of the first layout.
- The duct between the two turbines is not tied to the frame.
- The plate at the tip of the plug shows many small holes, but no methane reaches it.
- Two drain stubs and one gas supply stub on the valves end without a tube.
- One flange design is used at nearly every pipe joint. The outside critic asked for three families.
- The engine cannot really tilt: each inlet line has only one swivel, beside the pivot, and its top is held by the fixed frame.
- Many cable bends are far tighter than on real engines, and 33 long stretches have no clip. There are no slack loops at the plugs.
- Valves: neither the worm of the oxygen valve nor the lift screw of the bypass valve is sure to hold its place without power; one outer stem seal of the
  methane valve is drawn facing the wrong way; two gears sit on round shafts with nothing to stop them slipping.
- Three clamps in aluminium 7075 hold ducts that are calculated at about 150 degrees Celsius, where that alloy softens for good.
- Some parts carry a stand-in material because the list had no better one: circuit chips, the vibration sensor's crystal, soft-iron cores.
- Many safety wires are drawn only looping round nuts and bolt heads, not through a hole. As drawn they would hold little.
- There are no locating pins at the housing joints of the methane pump.

## What the checks do not see
- The leak test misses openings narrower than about 0.5 mm. It tests connection, not tightness.
- Strength, vibration, bearing loads and shaft whirl are not calculated.
- The assembly test covers the whole way in, on two grids of columns (first 0.12 to 0.35 mm apart, coarser for wide parts; second 0.25 mm). It ignores contact up to about
  0.1 mm and clashes smaller than 0.2 square mm. It cannot see tilting or turning on the way in, or whether a hand or tool can reach. 244 parts counted as
  "formed in place", 208 of them braze rings, cannot be seen from outside once their neighbours are there.
- The 100 "not proven" steps were not looked at one by one: call them neither faults nor fine.

## What the work itself taught
| Fault | Found by | Missed by |
|---|---|---|
| Bellows walls too thin at the folds, seven pipes 4 mm short of their flanges | leak test on one module alone | overlap and contact checks |
| Pump, valve, plug and chamber designs that could not be put together | moving every part along its whole way in | every other check |
| Walls that melt | the estimates agent | the look of the thing |
| Four grey hoops hiding the ring | an outside critic who built nothing | the builders and the lead |

## Next
1. Decide on the injector posts.
2. Change the concept so that the walls survive on paper, then redraw the channels.
3. Give the ports more room, so that pipes can bend at 2.5 diameters or more.
4. Open the sources behind the formulas.
