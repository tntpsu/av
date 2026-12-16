using System;
using UnityEngine;

/// <summary>A rendered signal, independent from lane-change authority.</summary>
public sealed class EgoLaneSignal
{
    public int TargetLane { get; private set; } = -1;
    public int Side { get; private set; }
    public double AgeS { get; private set; }
    public bool Lit { get; private set; }
    private readonly Transform parent;
    private GameObject[] lamps;
    public EgoLaneSignal(Transform parent) { this.parent = parent; }

    public void Set(int lane, int side)
    {
        if (lane < 0) { TargetLane = -1; Side = 0; AgeS = 0; Lit = false; Show(); return; }
        if (side != -1 && side != 1) throw new ArgumentException("Signal side must be left or right");
        if (lane == TargetLane && side == Side) return;
        TargetLane = lane; Side = side; AgeS = 0; Lit = true;
        if (lamps == null) Build();
        Show();
    }

    public void Step(double dt)
    {
        if (TargetLane < 0) return;
        AgeS += dt; Lit = ((long)Math.Floor(AgeS * 2)) % 2 == 0; Show();
    }

    private void Build()
    {
        if (parent == null) return;
        Vector3 scale=parent.lossyScale;
        if (scale.x<=0 || scale.y<=0 || scale.z<=0) throw new InvalidOperationException("Positive ego scale required for meter-sized indicators");
        var anchor=new GameObject("EgoLaneSignalVisual").transform;
        anchor.SetParent(parent,false);
        // The actual car prefab is scaled1.85x1x4. Cancel that scale so these
        // positions/sizes remain meters in the car's rotating physical frame.
        anchor.localScale=new Vector3(1/scale.x,1/scale.y,1/scale.z);
        lamps = new GameObject[4];
        Shader shader = Shader.Find("Universal Render Pipeline/Lit") ?? Shader.Find("Standard");
        if (shader == null) throw new InvalidOperationException("A signal material is required");
        var material = new Material(shader); Color amber = new Color(1f,0.55f,0f);
        material.color = amber; material.SetColor("_BaseColor",amber); material.SetColor("_EmissionColor",amber*3);
        material.EnableKeyword("_EMISSION");
        // Exterior lenses emit outward. Explicit back-face culling prevents
        // the camera inside the vehicle from seeing an inward glowing surface.
        material.SetFloat("_Cull", (float)UnityEngine.Rendering.CullMode.Back);
        for (int i=0;i<4;i++)
        {
            var go = new GameObject("EgoLaneSignal"+i); go.transform.SetParent(anchor,false);
            go.transform.localPosition = new Vector3(i<2 ? -0.88f : 0.88f,0.35f,i%2==0 ? -2f : 2f);
            go.transform.localScale = new Vector3(0.12f,0.08f,0.1f);
            // Primitive geometry only: no added collider or Rigidbody.
            go.AddComponent<MeshFilter>().sharedMesh = LensMesh(i<2 ? -1 : 1, i%2==0 ? -1 : 1);go.AddComponent<MeshRenderer>().sharedMaterial=material;
            lamps[i]=go;
        }
    }

    private static Mesh LensMesh(int side, int end)
    {
        // Wraparound front/rear and side lenses, at the same exterior corners
        // and within the same physical footprint. There is no luminous top or
        // inward face: the old all-sided cube appeared as paint in our camera.
        var mesh = new Mesh();
        mesh.vertices = new[] {new Vector3(-.5f,-.5f,-.5f),new Vector3(.5f,-.5f,-.5f),
            new Vector3(.5f,.5f,-.5f),new Vector3(-.5f,.5f,-.5f),new Vector3(-.5f,-.5f,.5f),
            new Vector3(.5f,-.5f,.5f),new Vector3(.5f,.5f,.5f),new Vector3(-.5f,.5f,.5f)};
        int[] sideFace = side < 0 ? new[] {0,4,7,0,7,3} : new[] {1,2,6,1,6,5};
        int[] endFace = end < 0 ? new[] {0,2,1,0,3,2} : new[] {4,5,6,4,6,7};
        var triangles = new int[12];
        Array.Copy(sideFace,0,triangles,0,6); Array.Copy(endFace,0,triangles,6,6);
        mesh.triangles = triangles;
        mesh.RecalculateNormals(); mesh.RecalculateBounds(); return mesh;
    }

    private void Show()
    {
        if (lamps == null) return;
        for (int i=0;i<4;i++) lamps[i].SetActive(TargetLane>=0 && Lit && (Side<0 ? i<2 : i>=2));
    }
}
