using System;
using System.Globalization;
using System.IO;
using System.Text;
using NUnit.Framework;
using UnityEngine;

public class DriverResponseModelReferenceTests
{
    private static readonly CultureInfo CI = CultureInfo.InvariantCulture;
    private static int Bits(float value) => BitConverter.ToInt32(BitConverter.GetBytes(value),0);
    private static string D(double value) => value.ToString("R",CI);
    private static void Input(int step,double dt,double gap0,double cancel,out bool indicated,out double gap)
    {
        double t=step*dt;
        indicated=cancel<0 || t<cancel || t>=8;
        gap=t<4 ? gap0 : -gap0;
    }

    [Test]
    public void NativeResponseReferenceCorpusMatchesCompiledLaw()
    {
        string export=Environment.GetEnvironmentVariable("AV_RESPONSE_CORPUS_OUTPUT");
        if(!String.IsNullOrEmpty(export))
        {
            Assert.IsFalse(File.Exists(export),"Never overwrite retained native reference evidence");
            var text=new StringBuilder("case_id,mode,gap0,cancel_at,dt,step,base_bits,indicated,gap,phase,role,age_s,offset_mps,rate_mps2,desired_bits\n");
            int id=0;
            for(int mode=0;mode<=3;mode++) foreach(double gap0 in new[]{-30.0,30.0}) foreach(double cancel in new[]{-1.0,.2,1.4,5.0})
            {
                double dt=id%2==0 ? (double).02f : .02;
                var r=new DriverGapResponse((DriverGapResponse.Mode)mode,1.5,.75,1,2,75);
                const float baseSpeed=9.1234567f;
                for(int i=0;i<1000;i++)
                {
                    bool indicated;double gap;Input(i,dt,gap0,cancel,out indicated,out gap);
                    r.Observe(indicated,indicated?2:-1,2,true,gap);
                    float speed=r.Step(baseSpeed,dt);
                    if(i%10!=0 && i!=999) continue;
                    text.Append(id).Append(',').Append(mode).Append(',').Append(D(gap0)).Append(',').Append(D(cancel)).Append(',').Append(D(dt)).Append(',').Append(i).Append(',').Append(Bits(baseSpeed)).Append(',').Append(indicated?1:0).Append(',').Append(D(gap)).Append(',').Append(r.Phase).Append(',').Append(r.Role).Append(',').Append(D(r.AgeS)).Append(',').Append(D(r.OffsetMps)).Append(',').Append(D(r.OffsetRateMps2)).Append(',').Append(Bits(speed)).Append('\n');
                }
                id++;
            }
            File.WriteAllText(export,text.ToString(),new UTF8Encoding(false));
            Assert.AreEqual(32,id);
            return;
        }
        string path=Path.GetFullPath(Path.Combine(Application.dataPath,"../../../tests/fixtures/native_driver_response_reference.csv"));
        Assert.IsTrue(File.Exists(path),"Native-generated response reference fixture required");
        int lastCase=-1,lastStep=-1,rows=0;DriverGapResponse response=null;
        foreach(string line in File.ReadAllLines(path))
        {
            if(line.StartsWith("case_id,") || line.Length==0) continue;
            string[] c=line.Split(',');Assert.AreEqual(15,c.Length);
            int id=int.Parse(c[0],CI),mode=int.Parse(c[1],CI),step=int.Parse(c[5],CI);
            double gap0=double.Parse(c[2],CI),cancel=double.Parse(c[3],CI),dt=double.Parse(c[4],CI);
            float baseSpeed=BitConverter.ToSingle(BitConverter.GetBytes(int.Parse(c[6],CI)),0);
            if(id!=lastCase){response=new DriverGapResponse((DriverGapResponse.Mode)mode,1.5,.75,1,2,75);lastStep=-1;lastCase=id;}
            float speed=0;
            for(int i=lastStep+1;i<=step;i++)
            {
                bool indicated;double gap;Input(i,dt,gap0,cancel,out indicated,out gap);
                response.Observe(indicated,indicated?2:-1,2,true,gap);speed=response.Step(baseSpeed,dt);
            }
            Assert.AreEqual(int.Parse(c[9],CI),response.Phase);Assert.AreEqual(int.Parse(c[10],CI),response.Role);
            Assert.AreEqual(double.Parse(c[11],CI),response.AgeS,1e-12);
            Assert.AreEqual(double.Parse(c[12],CI),response.OffsetMps,1e-12);
            Assert.AreEqual(double.Parse(c[13],CI),response.OffsetRateMps2,1e-12);
            Assert.AreEqual(int.Parse(c[14],CI),Bits(speed));lastStep=step;rows++;
        }
        Assert.AreEqual(3232,rows);
    }
}
