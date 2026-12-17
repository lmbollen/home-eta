"""Pure-Python core of home_eta: no Home Assistant imports, so it can be tested and run offline.

geo      distances and bearings on the earth's surface
points   location points and the home zone
features turns the last few minutes of points into a feature vector
trips    turns a point history into labelled training samples
model    the learned ETA model and the heuristic it falls back to
"""
