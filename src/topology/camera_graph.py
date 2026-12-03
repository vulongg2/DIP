\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\


import os
import json
import networkx as nx


class CameraTopology:
    def __init__(self, config_path=None):
\
\
\
\

        self.graph = nx.Graph()
        if config_path and os.path.exists(config_path):
            self._load_from_json(config_path)
        else:
            self._build_default_topology()

    def _build_default_topology(self):
\
\
\
\


        self.graph.add_node("Cam_1", name="Entrance (Cua vao)", zone_id=1, coords=(100, 200))
        self.graph.add_node("Cam_2", name="Hallway (Hanh lang)", zone_id=2, coords=(300, 200))
        self.graph.add_node("Cam_3", name="Office (Van phong)", zone_id=3, coords=(500, 200))


        self.graph.add_edge("Cam_1", "Cam_2", min_sec=0.5, max_sec=60.0, distance_m=10.0)
        self.graph.add_edge("Cam_2", "Cam_3", min_sec=0.5, max_sec=60.0, distance_m=12.0)

    def _load_from_json(self, config_path):

        try:
            with open(config_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for node in data.get("nodes", []):
                self.graph.add_node(
                    node["id"],
                    name=node.get("name", node["id"]),
                    zone_id=node.get("zone_id", 1),
                    coords=tuple(node.get("coords", (100, 100)))
                )
            for edge in data.get("edges", []):
                self.graph.add_edge(
                    edge["source"],
                    edge["target"],
                    min_sec=edge.get("min_sec", 0.5),
                    max_sec=edge.get("max_sec", 60.0),
                    distance_m=edge.get("distance_m", 10.0)
                )
        except Exception as e:
            print(f"[!] Loi doc topology json ({e}), dung cau hinh mac dinh.")
            self._build_default_topology()

    def is_adjacent(self, cam_a, cam_b):

        if cam_a == cam_b:
            return True
        return self.graph.has_edge(cam_a, cam_b)

    def is_transition_valid(self, prev_cam, new_cam, time_delta_sec):
\
\
\
\
\
\
\


        if prev_cam == new_cam:
            return time_delta_sec <= 120.0


        if not self.graph.has_node(prev_cam) or not self.graph.has_node(new_cam):
            return True


        try:
            path = nx.shortest_path(self.graph, source=prev_cam, target=new_cam)
            total_min_sec = 0.0
            total_max_sec = 0.0

            for i in range(len(path) - 1):
                edge_data = self.graph[path[i]][path[i + 1]]
                total_min_sec += edge_data.get("min_sec", 0.5)
                total_max_sec += edge_data.get("max_sec", 60.0)


            if time_delta_sec < total_min_sec:
                return False
            if time_delta_sec > total_max_sec:
                return False
            return True
        except (nx.NetworkXNoPath, nx.NodeNotFound):

            return False

    def get_zone_info(self, cam_id):

        if self.graph.has_node(cam_id):
            return self.graph.nodes[cam_id]
        return {"name": f"Camera {cam_id}", "zone_id": 0, "coords": (0, 0)}

    def get_all_cameras(self):

        return list(self.graph.nodes())
